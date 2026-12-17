"""Rule-based question parser: plain-English question -> (category, params).

No LLM and no network calls. It finds the pieces of a question with word
lists and patterns (player, team, stats, numbers, season), then picks one of
the five categories with a few ordered keyword rules. The params dict it
builds is what engine.handlers.follow_query expects.

    >>> parse("How many 30-point games does Luka have against the Lakers?")
    ('game_count', {'player': 'Luka Dončić', 'opponent': 'LAL', 'conditions': {'pts': 30}})

When a question can't be parsed, the category is "unknown"; ask() logs those to
handlers.failed_queries so you can see which words or rules to add.
"""

import re
import unicodedata
from collections import Counter
from functools import lru_cache

from engine import roster

from engine.handlers import follow_query
from engine.vocab import (ATTEMPTS_FOR, ATTEMPTS_WORDS, CURRENT_SEASON, NICKNAMES,
                          NOT_NAMES, STATS, STOPWORDS, TEAMS)

PCT_STATS = {"fg_pct", "fg3_pct", "ft_pct"}
SEASON_RE = re.compile(r"\b((?:19|20)\d\d)\s*[-/]\s*(\d\d)\b")
NUMBER_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(\s*\+|\s+or\s+more|\s+or\s+better|\s+plus)?")


def normalize(text):
    """Lowercase, drop accents and possessives, turn hyphens into spaces."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = text.replace("’", "'").replace("+/-", " plus minus ")
    text = re.sub(r"'s\b", "", text)
    text = text.replace("'", "").replace("-", " ")
    text = re.sub(r"\b(\d+) three\b(?! point)", r"\1 threes", text)  # "10-three games"
    text = re.sub(r"[?,!;:()\"]|\.(?!\d)", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------- lookups

@lru_cache(maxsize=1)
def _phrases():
    """(phrase, kind, value) for stats, teams and nicknames, longest first."""
    out = [(p, "stat", stat) for stat, words in STATS.items() for p in words]
    out += [(p, "team", abbr) for abbr, words in TEAMS.items() for p in words]
    out += [(normalize(p), "player", name) for p, name in NICKNAMES.items()]
    out += [(p, "attempts", None) for p in ATTEMPTS_WORDS]
    out += [("games", "games", None), ("game", "games", None)]
    return sorted(out, key=lambda x: -len(x[0]))


@lru_cache(maxsize=1)
def _name_tables():
    """Normalized full names (all players) and unique last names (active)."""
    full = {}
    for p in sorted(roster.get_players(), key=lambda p: not p["is_active"]):
        full.setdefault(normalize(p["full_name"]), p["full_name"])
    active = roster.get_active_players()
    counts = Counter(normalize(p["last_name"]) for p in active)
    last = {normalize(p["last_name"]): p["full_name"] for p in active
            if counts[normalize(p["last_name"])] == 1}
    # then notable careers (8,000+ points), for players not playing this season:
    # "Westbrook", "Bird", "Olajuwon". Only names no current player has and no
    # other notable player shares ("Malone" stays ambiguous: Karl and Moses).
    notable = _notable_players()
    # "Porter Jr." also takes "Porter", so Terry Porter can't claim it
    taken = set(counts) | {re.sub(r" (jr|sr|ii|iii|iv)$", "", k) for k in counts}
    ncounts = Counter(normalize(n.split()[-1]) for n in notable.values())
    for pid, name in notable.items():
        key = normalize(name.split()[-1])
        if key not in taken and ncounts[key] == 1:
            last.setdefault(key, name)
    for word in NOT_NAMES | STOPWORDS:
        last.pop(word, None)
    return full, last


def _notable_players(min_pts=8000):
    """{player_id: full name} for long careers, from career_totals."""
    import sqlite3
    from engine.handlers import DB_PATH
    try:
        conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
        try:
            rows = conn.execute("SELECT player_id, player_name FROM career_totals WHERE pts >= ?",
                                (min_pts,)).fetchall()
        finally:
            conn.close()
    except sqlite3.Error:
        return {}
    known = {p["id"]: p["full_name"] for p in roster.get_players()}
    return {pid: known.get(pid, name) for pid, name in rows if name}


# ---------------------------------------------------------------- extraction

def _find_phrases(text, covered):
    """Match vocab phrases, longest first, never overlapping each other or the
    already-covered positions. Returns a sorted list of dicts and the updated
    set of covered character positions."""
    covered, found = set(covered), []
    for phrase, kind, value in _phrases():
        pattern = r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])"
        for m in re.finditer(pattern, text):
            span = set(range(m.start(), m.end()))
            if span & covered:
                continue
            covered |= span
            found.append({"kind": kind, "value": value,
                          "start": m.start(), "end": m.end()})
    return sorted(found, key=lambda f: f["start"]), covered


def _find_name(text, covered, sizes, table):
    """First run of `sizes` adjacent words found in `table`.
    Returns (full_name, covered positions) or (None, set())."""
    tokens = [m for m in re.finditer(r"[a-z0-9]+", text)
              if not set(range(m.start(), m.end())) & covered]
    for n in sizes:
        for i in range(len(tokens) - n + 1):
            window = tokens[i:i + n]
            # words must be next to each other in the question
            if any(window[j + 1].start() - window[j].end() > 1 for j in range(n - 1)):
                continue
            key = " ".join(m.group() for m in window)
            if key in table:
                return table[key], set(range(window[0].start(), window[-1].end()))
    return None, set()


def _find_all_names(text, covered, sizes, table):
    """Every name from `table` in the text, as (position, full_name)."""
    names = []
    while True:
        name, span = _find_name(text, covered, sizes, table)
        if not name:
            return names, covered
        names.append((min(span), name))
        covered = covered | span


def _find_players(text):
    """Find every player named, then match the remaining words against the vocab.

    Order matters: full names first ("LeBron James" before the nickname
    "lebron"), then nicknames, then unique last names of active players.
    Returns players in the order they appear, without repeats.
    """
    full, last = _name_tables()
    names, covered = _find_all_names(text, set(), (4, 3, 2), full)
    found, covered = _find_phrases(text, covered)
    names += [(f["start"], f["value"]) for f in found if f["kind"] == "player"]
    more, covered = _find_all_names(text, covered, (2, 1), last)
    names += more
    found = [f for f in found if f["kind"] != "player"]
    players = list(dict.fromkeys(name for _, name in sorted(names)))
    return players, found, covered


def _pair_numbers(text, found, covered):
    """Attach each number to the stat (or 'games'/'attempts') right after it,
    e.g. '30 point games' -> ('pts', 30), 'at least 400 attempts' -> ('attempts', 400)."""
    pairs = []
    for m in NUMBER_RE.finditer(text):
        if m.start() in covered:
            continue
        value = float(m.group(1))
        value = int(value) if value.is_integer() else value
        nxt = next((f for f in found if f["start"] >= m.end()), None)
        if nxt and re.fullmatch(r"\s*", text[m.end():nxt["start"]]):
            nxt["paired"] = True
            pairs.append((nxt["kind"], nxt["value"], value))
        elif re.search(r"\b(dropped|drop|drops|scored|score|scores|scoring|put up|puts up|had)\s+$",
                       text[:m.start()]):
            # a bare number after a scoring verb: "dropped 40 on the Clippers"
            pairs.append(("stat", "pts", value))
    return pairs


def _extract(question):
    text = normalize(question)

    season = None
    start = int(CURRENT_SEASON[:4]) - 1
    last_season = f"{start}-{str(start + 1)[-2:]}"
    named = [f"{a}-{b}" for a, b in SEASON_RE.findall(question.lower())]
    if named:
        text = normalize(SEASON_RE.sub(" ", question.lower()))
    this_ = re.search(r"\b(this|current) (season|year)\b", text)
    last_ = re.search(r"\blast (season|year)\b", text)
    compared = re.search(r"\b(vs|versus|compared|compare|than)\b", text)
    # every season mentioned, in order: "this season vs last season" -> two
    seasons = list(dict.fromkeys(named + ([CURRENT_SEASON] if this_ else [])
                                 + ([last_season] if last_ else [])))
    if len(seasons) == 1 and last_ and compared and not named:
        seasons = [CURRENT_SEASON, last_season]  # "compared to last year"
    season = seasons[0] if seasons else None

    players_found, found, covered = _find_players(text)

    # an uppercase abbreviation like "LAL" or "BOS" in the original question
    teams = [f["value"] for f in found if f["kind"] == "team"]
    teams += [a for a in re.findall(r"\b[A-Z]{3}\b", question) if a in TEAMS]

    limit = None
    m = re.search(r"\btop (\d+)\b", text)
    if m:
        limit = int(m.group(1))
        text = text[:m.start()] + "top " + " " * len(m.group(1)) + text[m.end():]

    pairs = _pair_numbers(text, found, covered)
    stats = list(dict.fromkeys(f["value"] for f in found
                               if f["kind"] == "stat" and not f.get("paired")))

    home_away = None
    home = re.search(r"\bat home\b|\bhome games\b|\bhome\b", text)
    away = re.search(r"\bon the road\b|\baway games\b|\broad games\b|\b(away|road)\b", text)
    if home and away:
        home_away = "split"  # "at home vs on the road"
    elif re.search(r"\bat home\b|\bhome games\b", text):
        home_away = "home"
    elif re.search(r"\bon the road\b|\baway games\b|\broad games\b", text):
        home_away = "away"

    return {"text": text, "players": players_found,
            "player": players_found[0] if players_found else None,
            "team": teams[0] if teams else None,
            "season": season, "seasons": seasons, "stats": stats, "pairs": pairs,
            "limit": limit, "home_away": home_away}


def _thresholds(pairs, pct_stat=None):
    """Split number pairs into stat minimums, min_games, and min_minutes."""
    conditions, extra = {}, {}
    for kind, stat, value in pairs:
        if kind == "games":
            extra["min_games"] = value
        elif kind == "attempts":
            conditions[ATTEMPTS_FOR.get(pct_stat, "fga")] = value
        elif kind == "stat":
            conditions[stat] = value
    return conditions, extra


def _decade(text):
    """'the 90s' -> 1990, '2010s' -> 2010, "80's" -> 1980."""
    m = re.search(r"\b(19|20)?(\d)0 ?s\b", text)
    if not m:
        return None
    if m.group(1):
        return int(m.group(1) + m.group(2) + "0")
    digit = int(m.group(2))
    return 2000 + digit * 10 if digit <= 2 else 1900 + digit * 10


def _all_nba_params(x, has):
    params = {}
    if has(r"\bsuperstars?\b|\bstars\b"):
        params["superstars"] = True
    for pattern, team in ((r"\b(1st|first) team\b", "1st"), (r"\b(2nd|second) team\b", "2nd"),
                          (r"\b(3rd|third) team\b", "3rd")):
        if has(pattern):
            params["team"] = team
    if x["season"]:
        params["season"] = x["season"]
    decade = _decade(x["text"])
    if decade:
        params["decade"] = decade
    if x["limit"]:
        params["limit"] = x["limit"]

    if has(r"\bcareer (length|lengths|span)\b|\bhow long\b|\bcareers?\b.*\b(last|lasted|long|longer|shorter)\b"):
        view = "career_length"
    elif has(r"\boldest\b"):
        view = "oldest"
    elif has(r"\byoungest\b"):
        view = "youngest"
    elif x["player"]:
        view = "player"
        params["player"] = x["player"]
    elif has(r"\b(older|younger|age|ages|aging|ageing|how old)\b"):
        view = "season" if x["season"] else "age_trend"
    elif x["season"]:
        view = "season"
    else:
        view = "most"
    params["view"] = view
    return params


def _shot_value_params(text):
    """Shot-type, zone and end-of-game filters if the question is about shot value,
    else None. Needs a shot-type or zone word, or an explicit per-shot phrase."""
    from engine.shots import ACTIONS, ZONES
    params = {}
    for word in sorted(ACTIONS, key=len, reverse=True):
        if re.search(rf"\b{word}\b", text):
            params["action"], params["action_word"] = ACTIONS[word], word
            break
    for word in sorted(ZONES, key=len, reverse=True):
        if re.search(rf"\b{word}\b", text):
            params["zone"] = word
            break
    if re.search(r"\b(at the buzzer|buzzer beaters?|game winners?|game winning|last second|"
                 r"final seconds?)\b", text):
        params["late"] = True
    explicit = re.search(r"\b(per shot|points per shot|shot chart|shot value|expected points|"
                         r"shot quality|hot zones?|where does \w+( \w+)? (score|shoot)|"
                         r"(best|favorite|favourite) (spots?|zones?|places? to shoot))\b", text)
    if not params and not explicit:
        return None
    if set(params) == {"late"} and not explicit:
        return None  # "game winners" alone isn't a shot-value question
    return params


# ---------------------------------------------------------------- intent

def parse(question):
    """Return (category, params) for a question, or ("unknown", {})."""
    x = _extract(question)
    text, player, stats = x["text"], x["player"], x["stats"]
    has = lambda pattern: re.search(pattern, text) is not None

    def add_filters(params, opponent=True):
        if opponent and x["team"]:
            params["opponent"] = x["team"]
        if x["season"]:
            params["season"] = x["season"]
        if x["home_away"] in ("home", "away"):
            params["home_away"] = x["home_away"]
        return params

    # long-run projections: "will a team go 82-0?", "when will a team beat 73-9?",
    # "will anyone score 100 in a game again?", "will anyone average 50 again?"
    proj = _projection_key(has)
    if proj:
        return "projection", {"key": proj}

    # "most technical fouls this season", "how many techs does Draymond have?",
    # "who has been ejected the most?" (ESPN counts; nba_api only has personal fouls)
    if has(r"\btechnicals?\b|\btechs?\b|\bflagrants?\b|\beject(ed|ion|ions|s)?\b|\bthrown out\b"):
        stat = ("flagrant" if has(r"\bflagrants?\b")
                else "ejections" if has(r"\beject|\bthrown out\b") else "tech")
        params = {"stat": stat}
        if player:
            params["player"] = player
        elif x["team"]:
            params["team"] = x["team"]
        return "discipline", params

    # (before the All-NBA rule, which "all nba" and "all star" would trigger)
    # compare at the same age: "Wemby vs Wilt at the same age", "LeBron vs Kobe
    # championships at 25" (through age 25), "Jordan and Kobe by age 30"
    at_age = re.search(r"\b(?:at|by|through|before|thru)\s+(?:the\s+)?(?:age\s+(?:of\s+)?)?"
                       r"(1[89]|[234]\d)\b(?!\s*(?:points?|pts|rebounds?|assists?|games?|"
                       r"minutes?|steals?|blocks?|threes?|\+|-))", text)
    if len(x["players"]) >= 2 and (at_age or has(r"\bsame age\b|\bsame point\b|\bat this age\b")):
        params = {"players": x["players"], "stats": stats or ["pts", "reb", "ast"]}
        if at_age:
            params["age"] = int(at_age.group(1))
        honors = [kind for kind, pattern in (
            ("title", r"\b(championships?|titles?|rings?)\b"),
            ("finals_mvp", r"\bfinals mvps?\b"),
            ("mvp", r"(?<!finals )\bmvps?\b"),
            ("all_nba", r"\ball nba\b"),
            ("all_star", r"\ball stars?\b")) if has(pattern)]
        if honors:
            params["honors"] = honors
        return "compare_at_age", params

    # head coaches: "Popovich's record", "winningest coaches", "do mid-season firings work?"
    coach = _coach_params(x, has)
    if coach:
        return "coach", coach

    # All-NBA / "superstars" questions (All-NBA selections stand in for superstars)
    if has(r"\ball nba\b|\bsuperstars?\b|\bstars\b"):
        return "all_nba", _all_nba_params(x, has)

    # "why did 20-rebound games disappear?": the rebounding breakdown
    if (has(r"\b(why|what happened|explain|reason|reasons|cause|causes)\b")
            and ("reb" in stats or has(r"\brebound(s|ing)?\b|\bboards\b")) and not player):
        return "rebounding", {}

    # all-time career leaders and records: "will anyone beat Curry's 3PT record?",
    # "who has the most career points?", "where does LeBron rank all-time in assists?"
    chase = has(r"\b(beat|beats|break|breaks|broken|pass|passes|catch|surpass|top)\b.*\brecord\b"
                r"|\brecord\b.*\b(beat|break|broken|pass|catch|surpass|fall|falls|fallen)\b"
                r"|\b(will|can) anyone\b")
    stat_record = (has(r"\brecords?\b") and stats
                   and not has(r"\b(win|wins|won|loss|losses|when|w l|record vs|record against)\b"))
    all_time_list = has(r"\ball time\b") or (
        not player and stats and has(r"\bcareer\b") and has(r"\b(most|leaders?|leads|who)\b"))
    if stats and (chase or stat_record or all_time_list):
        params = {"stat": stats[0]}
        if chase:
            params["chase"] = True
            # named players ride along: the handler drops the record holder and answers
            # for a challenger ("what are the odds Wemby beats LeBron's record?")
            named = x.get("players") or ([player] if player else [])
            if named:
                params["players"] = list(named)
            # "when will someone break it?": anyone, ever, not today's challengers
            if has(r"\b(how many years|how long|when will|when does|when is|what year|by when|"
                   r"until|ever|inevitabl\w*|someday|eventually)\b"):
                params["horizon"] = True
        elif player and not stat_record:
            params["player"] = player
        if x["limit"]:
            params["limit"] = x["limit"]
        return "all_time", params

    # shot value: "Randle turnaround jumpers", "Curry points per shot from the corner"
    sv = _shot_value_params(text)
    if player and len(x["players"]) == 1 and sv is not None:
        params = {"player": player, **sv}
        if x["season"]:
            params["season"] = x["season"]
        return "shot_value", params

    # big games: "how rare is a 46-point, 15-rebound game?", "who has the most 40 point games?"
    line_pairs = {stat: v for kind, stat, v in x["pairs"] if kind == "stat"}
    line_ok = line_pairs and set(line_pairs) <= {"pts", "reb", "ast", "stl", "blk", "fg3m"}
    rare = has(r"\bhow (rare|common|often|unusual|remarkable|special)\b|\b(anyone|anybody|"
               r"in history|all time|ever been done|other eras?|any era)\b")
    most_players = (not player and has(r"\b(who|which players?)\b.*\bmost\b")
                    and not has(r"\bin (a|one) game\b"))
    if line_ok and ((not player and (rare or most_players
                                     or has(r"\bhow many (times|games|players)\b")))
                    or (player and len(x["players"]) == 1
                        and has(r"\bhow (rare|common|unusual|remarkable|special)\b"))):
        params = {"line": line_pairs}
        if player:
            params["player"] = player
        if most_players:
            params["most"] = True
            if x["season"]:
                params["season"] = x["season"]
        return "big_game", params

    triple_double = has(r"\btriple doubles?\b")
    double_double = has(r"(?<!triple )\bdouble doubles?\b")

    def game_conditions():
        conditions, _ = _thresholds(x["pairs"])
        if triple_double:
            # approximation: nearly every triple-double is points/rebounds/assists
            conditions.update({"pts": 10, "reb": 10, "ast": 10})
        elif double_double:
            conditions["double_double"] = True  # 10+ in two of pts/reb/ast/stl/blk
        return conditions

    # age: "how old is LeBron", "when was Wemby born"
    if player and len(x["players"]) == 1 and has(r"\bhow old\b|\bborn\b|\bbirthday\b|\bage\b") \
            and not stats:
        return "age", {"player": player}


    # compare: two or more players named
    if len(x["players"]) >= 2:
        return "compare_players", add_filters({"players": x["players"],
                                               "stats": stats or ["pts", "reb", "ast"]})

    # win-loss record: "Luka's record when he scores 40+", "Curry's record vs the Lakers"
    if player and has(r"\b(record|win loss|win percentage|win pct|win %)\b|\bhow many (wins|games did \w+ win)\b"):
        params = {"player": player}
        conditions = game_conditions()
        if conditions:
            params["conditions"] = conditions
        return "record", add_filters(params)

    # streaks: "longest streak of 30 point games", "triple doubles in a row"
    if player and has(r"\b(streaks?|straight|consecutive|in a row)\b"):
        conditions = game_conditions()
        if conditions:
            return "streak", add_filters({"player": player, "conditions": conditions})

    # recent form: "Curry's last 10 games", "how has Luka played lately"
    m = re.search(r"\blast (\d+|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty)\b", text)
    one = has(r"\b(last|latest|most recent|previous) (game|night|outing)\b")
    if player and (m or one or has(r"\b(lately|recently|recent|last few games|past few games)\b")):
        words = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
                 "nine": 9, "ten": 10, "fifteen": 15, "twenty": 20}
        n = (int(m.group(1)) if m.group(1).isdigit() else words[m.group(1)]) if m else 1 if one else 5
        params = {"player": player, "n": n}
        if stats:
            params["stats"] = stats
        return "recent_games", add_filters(params)

    # single-game highs: "career high", "most points in a game"
    single_game = has(r"\b(career highs?|in (a|one) game|single game|in a night|one night)\b")
    if player and single_game and not x["pairs"]:
        params = {"player": player, "stat": stats[0] if stats else "pts"}
        if has(r"\b(lowest|fewest|worst)\b"):
            params["ascending"] = True
        if x["limit"]:
            params["limit"] = x["limit"]
        return "best_games", add_filters(params)

    # career totals
    if player and has(r"\bcareer\b") and not has(r"\bseason\b"):
        return "career_stat", {"player": player, "stats": stats or ["pts", "reb", "ast"]}

    # counting games: "how many 30 point games", "how many triple doubles", and the
    # short forms "SGA 40-point games", "Jokic triple doubles", "Luka games with 30+"
    counting = has(r"\bhow many\b|\bnumber of\b|\bcount\b|\bhow often\b|\bever\b|\btimes\b")
    short_form = (has(r"\b(games|nights)\b|\b(triple|double)[- ]?doubles\b")
                  and not has(r"\b(average|averages|avg|per game|ppg|rpg|apg|percent|percentage|rate|share)\b"))
    if player and (x["pairs"] or triple_double or double_double) and (counting or short_form):
        conditions = game_conditions()
        if conditions:
            return "game_count", add_filters({"player": player, "conditions": conditions})

    # best / worst season
    if player and has(r"\bseasons?\b") and has(r"\b(best|worst|top|highest|lowest|greatest)\b"):
        stat = stats[0] if stats else "pts"
        conditions, extra = _thresholds(x["pairs"], stat)
        params = {"player": player, "stat": stat, **extra}
        if conditions:
            params["min"] = conditions
        if has(r"\b(worst|lowest)\b") and stat != "tov":
            params["ascending"] = True
        return "best_season", params

    # league leaders: no player named, a stat, and asks who leads / is top.
    # "most assists in a game" is a single-game question, which season totals
    # can't answer, so it's left unparsed rather than answered as a per-game average.
    if not player and stats and not single_game and has(r"\b(who|leads?|leaders?|leading|top|most|highest|lowest|fewest|best)\b"):
        stat = stats[0]
        conditions, extra = _thresholds(x["pairs"], stat)
        params = {"stat": stat, **extra}
        if "min" in conditions:
            params["min_minutes"] = conditions.pop("min")
        if conditions:
            params["min"] = conditions
        if x["team"]:
            params["team"] = x["team"]
        if x["limit"]:
            params["limit"] = x["limit"]
        if x["season"]:
            params["season"] = x["season"]
        if has(r"\btotals?\b"):
            params["per"] = "total"
        if has(r"\b(lowest|fewest)\b"):
            params["ascending"] = True
        return "league_leaders", params

    # a player's numbers, optionally vs a team / in a season / home or away
    if player and (stats or has(r"\b(averag\w*|numbers|stats|statline|line|doing)\b")):
        params = add_filters({"player": player, "stats": stats or ["pts", "reb", "ast"]})
        if len(x["seasons"]) >= 2:
            params.pop("season", None)
            params["split"] = {"season": x["seasons"]}
        elif x["home_away"] == "split":
            params["split"] = {"home_away": ["home", "away"]}
        return "player_averages", params

    return "unknown", {}


# ---------------------------------------------------------------- unread words

# Words that never change what a question asks: grammar, plus words every
# category treats the same way ("made", "scored"). STOPWORDS are included too.
FUNCTION_WORDS = {
    "he", "she", "him", "it", "its", "they", "them", "i", "me", "my", "you", "your",
    "be", "been", "being", "were", "can", "could", "would", "should", "where", "there",
    "if", "so", "as", "from", "into", "about", "s", "whats", "made", "make", "makes",
    "making", "score", "scored", "scores", "scoring", "shooting", "show", "tell",
    "give", "list", "now", "currently", "far", "averaged",
}

# Words a category's rules read, so they aren't ignored when that category answers.
@lru_cache(maxsize=1)
def _coach_names():
    """Normalized full names and unique last names of every head coach in
    coach_stints (engine/coaches.py). Empty when the table isn't built."""
    import sqlite3
    from engine.handlers import DB_PATH
    try:
        with sqlite3.connect(DB_PATH) as conn:
            names = [r[0] for r in conn.execute("SELECT DISTINCT coach FROM coach_stints")]
    except sqlite3.Error:
        names = []
    full = {normalize(n): n for n in names}
    counts = Counter(k.split()[-1] for k in full)
    last = {k.split()[-1]: v for k, v in full.items() if counts[k.split()[-1]] == 1 and len(k.split()) > 1}
    for word in NOT_NAMES | STOPWORDS:
        last.pop(word, None)
    return full, last


def _find_coaches(text, keyword):
    """Coaches named in the text: full names always, last names only when the
    question says "coach" (Kerr, Kidd and Rivers are players too)."""
    full, last = _coach_names()
    found, covered = [], set()
    for table, use in ((full, True), (last, keyword)):
        if not use:
            continue
        for key in sorted(table, key=len, reverse=True):
            for m in re.finditer(r"(?<![a-z0-9])" + re.escape(key) + r"(?![a-z0-9])", text):
                span = set(range(m.start(), m.end()))
                if not span & covered:
                    covered |= span
                    found.append((m.start(), table[key]))
    return list(dict.fromkeys(n for _, n in sorted(found)))


def _coach_params(x, has):
    keyword = has(r"\bcoach\w*\b")
    firing = has(r"\bfir(e|ed|es|ing|ings)\b|\bmid ?season (coaching )?changes?\b|\bcoaching changes?\b"
                 r"|\bnew coach(es)?\b.*\b(mid ?season|during)\b")
    names = _find_coaches(x["text"], keyword or firing)
    if not (keyword or firing):
        # a bare name counts only for coaches who never played ("Popovich's record")
        full, _ = _name_tables()
        names = [n for n in names if normalize(n) not in full]
        if not names or x["stats"]:
            return None
    params = {}
    if x["team"]:
        params["team"] = x["team"]
    if firing:
        return {"kind": "firing", **params}
    if has(r"\b(effect|effects|impact|difference|turnaround|turn around|improve\w*|matters?|transform\w*)\b"
           r"|\bbest new\b|\bbiggest\b"):
        return {"kind": "effect", **params, **({"coach": names[0]} if names else {})}
    if len(names) >= 2:
        return {"kind": "head_to_head", "coaches": names[:2], **params}
    if names:
        return {"kind": "record", "coach": names[0], **params}
    if has(r"\blongest\b|\btenure\b|\bserving\b"):
        return {"kind": "tenure", **params}
    sort = "wins"
    if has(r"\bpercentage\b|\bpct\b|\bbest record\b|\bwin rate\b|\bwinning\b"):
        sort = "pct"
    if has(r"\bmost games\b|\bmost seasons\b"):
        sort = "games"
    if has(r"\bactive\b|\bcurrent\b|\btoday\b|\bnow\b"):
        params["active"] = True
    return {"kind": "leaders", "sort": sort, **params}


def _projection_key(has):
    if has(r"\b82 0\b|\bundefeated\b|\bunbeaten\b|\bperfect (regular )?season\b|\bwin (all|every) 82\b"):
        return "team_perfect"
    if has(r"\b0 82\b|\bwinless\b|\blose (all|every) 82\b|\bwithout (a|winning a) (win|game)\b"):
        return "team_winless"
    if has(r"\b9 73\b|\bworst record ever\b|\bworse than 9\b|\b[0-8] (wins|win)\b.*\bseason\b"):
        return "team_worst"
    if has(r"\b73 9\b|\b7[4-9] (wins|games)\b|\bwin 7[4-9]\b|\bbest record ever\b|\bbeat 73\b"):
        return "team_wins74"
    if has(r"\b100 (points?|pts)\b|\b100 point\b") and has(r"\b(game|night|again|ever|anyone|someone|will)\b") \
            and not has(r"\bteams?\b"):
        return "game100"
    if has(r"\baverag\w* 50\b|\b50 (points|pts) (a|per) game\b|\b50 ppg\b") \
            and has(r"\b(season|again|ever|anyone|someone|will)\b"):
        return "ppg50"
    return None


CATEGORY_WORDS = {
    "coach": {"coach", "coaches", "coached", "coaching", "head", "record", "records", "win", "wins",
              "won", "loss", "losses", "lost", "games", "game", "most", "all", "time", "ever", "history",
              "winningest", "best", "worst", "career", "who", "has", "have", "had", "the", "a", "an",
              "with", "for", "at", "in", "of", "vs", "versus", "against", "head", "to", "is", "are",
              "was", "do", "does", "did", "how", "many", "what", "fire", "fired", "fires", "firing",
              "firings", "midseason", "mid", "season", "seasons", "change", "changes", "new", "work",
              "works", "help", "helps", "effect", "effects", "impact", "difference", "turnaround",
              "improve", "improved", "improves", "matter", "matters", "biggest", "longest", "tenure", "tenured",
              "serving", "percentage", "pct", "winning", "among", "rate", "active", "current", "today", "now", "teams",
              "team", "nba", "when", "during", "really", "actually", "their", "his", "them", "it",
              "turn", "around", "transformed", "transform", "after", "before", "better", "worse"},
    "projection": {"how", "likely", "chance", "chances", "will", "would", "could", "can", "a", "an", "the",
                   "team", "teams", "ever", "go", "goes", "going", "finish", "finishes", "season",
                   "seasons", "when", "anyone", "someone", "somebody", "again", "score", "scores",
                   "average", "averages", "averaging", "points", "point", "pts", "game", "games",
                   "night", "in", "beat", "beats", "break", "breaks", "win", "wins", "lose", "loses",
                   "all", "every", "worse", "than", "record", "best", "worst", "undefeated",
                   "unbeaten", "perfect", "winless", "regular", "per", "ppg", "nba", "is", "are",
                   "to", "do", "does", "we", "see", "of", "probability", "possible", "there", "be",
                   "82", "0", "73", "9", "74", "100", "50", "years", "until", "long", "how"},
    "all_nba": {"nba", "team", "teams", "made", "selection", "selections", "selected",
                "first", "second", "third", "1st", "2nd", "3rd", "oldest", "youngest", "old",
                "older", "younger", "age", "ages", "aging", "ageing", "superstar",
                "superstars", "star", "stars", "length", "lengths", "span", "lasted", "last",
                "longer", "shorter", "careers", "nowadays", "today", "earlier", "then",
                "back", "used", "getting"},
    "rebounding": {"why", "happened", "explain", "reason", "reasons", "cause", "causes",
                   "disappear", "disappeared", "disappearing", "fade", "faded", "fading",
                   "decline", "declined", "declining", "fewer", "less", "rare", "rarer", "gone",
                   "go", "went", "away", "game", "games", "big", "men", "nights", "rebound",
                   "rebounds", "rebounding", "boards", "anymore", "players", "get", "20", "dont",
                   "nowadays", "today"},
    "all_time": {"anyone", "odds", "chance", "chances", "likely", "probability", "someone", "somebody", "years", "year", "long", "until", "ever",
                 "inevitable", "inevitably", "someday", "eventually", "get", "gets", "fall", "falls", "fallen",
                 "beat", "beats", "break", "breaks", "broken", "pass", "passes",
                 "catch", "surpass", "record", "records", "rank", "ranks", "ranked",
                 "ranking", "where"},
    "record": {"record", "win", "loss", "wins", "losses", "percentage", "pct", "when",
               "triple", "double", "doubles"},
    "streak": {"streak", "streaks", "longest", "straight", "consecutive", "row",
               "triple", "double", "doubles"},
    "recent_games": {"last", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "fifteen", "twenty", "lately", "recently", "recent", "played", "playing", "few",
                     "past", "latest", "previous", "night", "outing"},
    "age": {"old", "born", "birthday", "age"},
    "big_game": {"rare", "common", "often", "unusual", "remarkable", "special", "anyone",
                 "anybody", "history", "era", "eras", "any", "ever", "done", "happened",
                 "happen", "times", "game", "games", "line", "statline", "is", "be",
                 "would", "today", "nowadays", "other", "which", "players", "player", "nba",
                 "night", "performance", "outing"},
    "shot_value": {"per", "shot", "shots", "shoot", "spot", "spots", "favorite", "favourite",
                   "place", "places", "chart", "value", "expected", "quality", "hot",
                   "zone", "zones", "where", "buzzer", "beater", "beaters", "game", "winner",
                   "winners", "winning", "last", "second", "seconds", "final", "jumper",
                   "jumpers", "jump", "turnaround", "fadeaway", "fade", "away", "pull", "up",
                   "pullup", "step", "back", "stepback", "floater", "floaters", "hook",
                   "dunk", "dunks", "layup", "layups", "alley", "oop", "tip", "putback",
                   "putbacks", "driving", "cutting", "bank", "mid", "range", "midrange",
                   "paint", "restricted", "area", "rim", "corner", "three", "threes",
                   "above", "break", "spot", "spots", "efficient", "typically", "usually"},
    "best_games": {"high", "highs", "single", "one", "night", "nights", "date", "when"},
    "game_count": {"times", "often", "ever", "number", "count", "triple", "double",
                   "doubles"},
    "best_season": {"greatest"},
    "league_leaders": {"leading"},
    "discipline": {"technical", "technicals", "tech", "techs", "foul", "fouls", "flagrant",
                   "flagrants", "ejected", "ejection", "ejections", "eject", "thrown", "out",
                   "most", "leads", "lead", "leader", "leaders", "league", "who", "has", "have",
                   "been", "gotten", "got", "picked", "up", "player", "players"},
    "compare_players": {"compare", "comparison"},
    "compare_at_age": {"compare", "comparison", "same", "age", "point", "at", "this", "by",
                       "through", "before", "thru", "of", "championships", "championship",
                       "titles", "title", "rings", "ring", "won", "win", "how", "many",
                       "had", "have", "mvp", "mvps", "finals", "all", "nba", "star", "stars",
                       "teams", "team", "selections", "awards", "honors", "and"},
    "player_averages": {"statline", "line", "doing", "triple", "double", "compared",
                        "compare", "versus", "last"},
}


def unread_words(question, category):
    """Words in the question that the chosen category didn't read.

    The rules answer confidently even when they skip a word that changes the
    question: "30+ points with zero turnovers" becomes a count of 30-point games,
    "field goal percentage in wins" becomes a career average. A non-empty list
    means the rules probably answered a nearby question instead, and
    llm_sql.ask_hybrid hands the question to the LLM.
    """
    if category == "unknown":
        return []
    text = normalize(question)
    if SEASON_RE.search(question.lower()):
        text = normalize(SEASON_RE.sub(" ", question.lower()))
    # "this season", "last year": read by _extract as the season filter
    text = re.sub(r"\b(this|current|last) (season|year)\b", " ", text)
    _, _, covered = _find_players(text)
    if category == "coach":
        full, last = _coach_names()
        for key in (*full, *last):
            for m in re.finditer(r"(?<![a-z0-9])" + re.escape(key) + r"(?![a-z0-9])", text):
                covered |= set(range(m.start(), m.end()))
    known = STOPWORDS | FUNCTION_WORDS | CATEGORY_WORDS.get(category, set())
    out = []
    for m in re.finditer(r"[a-z0-9]+", text):
        word = m.group()
        if set(range(m.start(), m.end())) & covered or word in known:
            continue
        if re.fullmatch(r"\d+(\.\d+)?|\d0s|(19|20)\d0s", word) or word.upper() in TEAMS:
            continue  # numbers, "90s", "LAL": read by the extraction step
        out.append(word)
    return list(dict.fromkeys(out))


def ask(question):
    """Parse a question and answer it. Unparsed questions go to failed_queries.

    The result's "unread" lists words the parser skipped (see unread_words).
    """
    category, params = parse(question)
    if category == "unknown":
        result = follow_query("unknown", question, question)
    else:
        result = follow_query(category, params, question)
    return {**result, "question": question, "params": params,
            "unread": unread_words(question, category)}
