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
# a bare year names the season that ended in it, the way fans say it: "the 1996
# Bulls" are the 1995-96 Bulls. Not when a stat follows ("2000 points").
YEAR_RE = re.compile(r"(?<![\d-])\b(19[4-9]\d|20[0-4]\d)\b(?![-/]\d)(?!\s*\+|\s+(?:points?|pts|rebounds?|"
                     r"assists?|games?|minutes?|threes?|steals?|blocks?|career|total))")


def _season_mentions(question):
    """(['1995-96', ...] in order, the question with them removed), from
    "1995-96" / "1995/96" and bare years ("1996") between 1947 and next year."""
    low = question.lower()
    found = []
    def season(m):
        found.append((m.start(), f"{m.group(1)}-{m.group(2)}"))
        return " " * len(m.group(0))
    # "1990-1991" / "1990/1991": a season written with both years in full
    def full(m):
        a, b = int(m.group(1)), int(m.group(2))
        if b != a + 1:
            return m.group(0)
        found.append((m.start(), f"{a}-{str(b)[-2:]}"))
        return " " * len(m.group(0))
    low = re.sub(r"\b((?:19|20)\d\d)\s*[-/]\s*((?:19|20)\d\d)\b", full, low)
    low = SEASON_RE.sub(season, low)

    # two-digit seasons, "26-27" / "95-96": only when the second year follows the
    # first, so a score or a stat line ("73-9", "46-15") is never read as one
    def short(m):
        a, b = int(m.group(1)), int(m.group(2))
        if (a + 1) % 100 != b:
            return m.group(0)
        century = 2000 if a + 2000 <= int(CURRENT_SEASON[:4]) else 1900
        found.append((m.start(), f"{century + a}-{m.group(2)}"))
        return " " * len(m.group(0))
    low = re.sub(r"(?<![\d.])\b(\d\d)\s*[-/]\s*(\d\d)\b(?![\d.])", short, low)
    last_end = int(CURRENT_SEASON[:4]) + 1
    def year(m):
        y = int(m.group(1))
        if not 1947 <= y <= last_end:
            return m.group(0)
        found.append((m.start(), f"{y - 1}-{str(y)[-2:]}"))
        return " " * len(m.group(0))
    low = YEAR_RE.sub(year, low)
    return [s for _, s in sorted(found)], low
NUMBER_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(\s*\+|\s+or\s+more|\s+or\s+better|\s+plus)?")


def normalize(text):
    """Lowercase, drop accents and possessives, turn hyphens into spaces."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = text.replace("’", "'").replace("+/-", " plus minus ")
    text = re.sub(r"'s\b", "", text)
    text = text.replace("'", "").replace("-", " ")
    text = re.sub(r"\b(\d+) three\b(?! point)", r"\1 threes", text)  # "10-three games"
    # "takes / shoots / attempts 10 threes" counts attempts, not makes
    text = re.sub(r"\b(takes?|took|taking|shoots?|shot|shooting|attempts?|attempted|attempting|"
                  r"launch(?:es|ed)?|hoists?|hoisted|fires?|fired|puts? up)\s+(\d+\s*\+?|\d+ or more|at least \d+)\s+"
                  r"(threes|3s|3 pointers|three pointers|triples)\b", r"\1 \2 3pa", text)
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


def _ages(text):
    """(age, through_age, text without the phrase). "by 25" / "through age 25"
    is everything before turning 26; "at 20" / "age 20" / "20 years old" /
    "when he was 20" is the year he was 20. The phrase is removed so its
    number isn't read as a stat threshold."""
    age = through_age = None
    m = re.search(r"\b(by|through|thru|before)\s+(?:the\s+)?(?:age\s+(?:of\s+)?)?"
                  r"(1[89]|[234]\d)\b(?!\s*(?:points?|pts|rebounds?|assists?|games?|minutes?|"
                  r"steals?|blocks?|threes?|wins?|seasons?))", text)
    if m:
        # "before 25" stops at turning 25; "by 25" / "through 25" includes the year he was 25
        through_age = int(m.group(2)) - (1 if m.group(1) == "before" else 0)
        text = text[:m.start()] + " " + text[m.end():]
    else:
        m = re.search(r"\b(?:at|age)\s+(?:age\s+)?(?:of\s+)?(1[89]|[234]\d)\b(?!\s*(?:points?|pts|"
                      r"rebounds?|assists?|games?|minutes?|steals?|blocks?|threes?|wins?|percent|%))"
                      r"(?:\s+years?\s+old)?"
                      r"|\b(1[89]|[234]\d)\s+years?\s+old\b|\bwhen (?:he|she) was (1[89]|[234]\d)\b"
                      r"|\bas an? (1[89]|[234]\d) year old\b", text)
        if m:
            age = int(next(g for g in m.groups() if g))
            text = text[:m.start()] + " " + text[m.end():]

    return age, through_age, text


MONTHS = {m: i + 1 for i, m in enumerate("january february march april may june july august september october "
                                         "november december".split())}
MONTHS.update({m[:3]: i for m, i in list(MONTHS.items())})
MONTHS["sept"] = 9
_MONTH_RE = "|".join(sorted(MONTHS, key=len, reverse=True))
_DATE_RE = (rf"(?:(?P<mon>{_MONTH_RE})\.?\s+(?P<day>\d{{1,2}})(?!\d)(?:st|nd|rd|th)?(?:,?\s+(?P<y1>(?:19|20)\d\d))?"
            rf"|(?P<mon2>{_MONTH_RE})\.?\s+(?P<y2>(?:19|20)\d\d)"
            rf"|(?P<y3>(?:19|20)\d\d)(?![-/]\d))")


def _one_date(m, end=False):
    """A date from a _DATE_RE match: a missing year is the latest past one; a
    month alone is its first day (its last, as an end); a year alone, Jan 1 (Dec 31)."""
    import datetime as dt
    today = dt.date.today()
    g = m.groupdict()
    if g.get("mon"):
        mon, day = MONTHS[g["mon"]], int(g["day"])
        year = int(g["y1"]) if g.get("y1") else (today.year if (mon, day) <= (today.month, today.day) else today.year - 1)
        return dt.date(year, mon, min(day, 28 if mon == 2 else 30 if mon in (4, 6, 9, 11) else 31))
    if g.get("mon2"):
        mon, year = MONTHS[g["mon2"]], int(g["y2"])
        if end:
            nxt = dt.date(year + (mon == 12), mon % 12 + 1, 1)
            return nxt - dt.timedelta(days=1)
        return dt.date(year, mon, 1)
    year = int(g["y3"])
    return dt.date(year, 12, 31) if end else dt.date(year, 1, 1)


def _date_range(question):
    """(since, until, question without the phrase) from "since Dec 25, 2018",
    "since the trade" (since = "trade": his first game with his current team),
    "after January 1", "before 2020", "from March 2019 to May 2020". Dates
    are ISO strings; the phrase is removed so its year isn't read as a season."""
    low = question.lower()
    since = until = None
    m = re.search(r"\bsince (?:the |his |being )?(?:trade|traded|he was traded|joining|he joined|arriving)\b", low)
    if m:
        return "trade", None, question[:m.start()] + " " + question[m.end():]
    m = re.search(rf"\b(?:from|between)\s+(?P<a>{_DATE_RE.replace('?P<', '?P<a_')})\s+(?:to|through|until|and|-)\s+"
                  rf"(?P<b>{_DATE_RE.replace('?P<', '?P<b_')})", low)
    if m:
        a = re.match(_DATE_RE, m.group("a"))
        b = re.match(_DATE_RE, m.group("b"))
        since, until = _one_date(a).isoformat(), _one_date(b, end=True).isoformat()
        return since, until, question[:m.start()] + " " + question[m.end():]
    m = re.search(rf"\b(?:since|after|starting)\s+(?:the\s+)?{_DATE_RE}", low)
    if m:
        since = _one_date(m).isoformat()
        question = question[:m.start()] + " " + question[m.end():]
        low = question.lower()
    m = re.search(rf"\b(?:before|until|through|thru)\s+(?:the\s+)?(?:{_DATE_RE})", low)
    if m and (m.group("mon") or m.group("mon2") or m.group("y3")):
        until = _one_date(m, end=False).isoformat()
        question = question[:m.start()] + " " + question[m.end():]
    return since, until, question


def _extract(question):
    since, until, question = _date_range(question)
    text = normalize(question)

    season = None
    start = int(CURRENT_SEASON[:4]) - 1
    last_season = f"{start}-{str(start + 1)[-2:]}"
    named, cleaned = _season_mentions(question)
    if named:
        text = normalize(cleaned)
    this_ = re.search(r"\b(this|current) (season|year)\b", text)
    last_ = re.search(r"\blast (season|year)\b", text)
    compared = re.search(r"\b(vs|versus|compared|compare|than)\b", text)
    # every season mentioned, in order: "this season vs last season" -> two
    seasons = list(dict.fromkeys(named + ([CURRENT_SEASON] if this_ else [])
                                 + ([last_season] if last_ else [])))
    if len(seasons) == 1 and last_ and compared and not named:
        seasons = [CURRENT_SEASON, last_season]  # "compared to last year"
    season = seasons[0] if seasons else None

    age, through_age, text = _ages(text)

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
            "teams": list(dict.fromkeys(teams)),
            "season": season, "seasons": seasons, "stats": stats, "pairs": pairs,
            "limit": limit, "home_away": home_away, "age": age, "through_age": through_age,
            "since": since, "until": until}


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

def _strip_team_and_season(text, x):
    """The text without the team's words and the season: "cavs 2008 09" -> ""."""
    from engine.vocab import TEAMS
    for w in sorted(TEAMS.get(x["team"], []), key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(w)}\b", " ", text)
    text = re.sub(r"\b(19|20)\d\d( \d\d)?\b|\b\d\d \d\d\b|\bthis\b|\blast\b|\bcurrent\b", " ", text)
    return text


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
        if x["age"] is not None:
            params["age"] = x["age"]
        if x["through_age"] is not None:
            params["through_age"] = x["through_age"]
        if x.get("since"):
            params["since"] = x["since"]
        if x.get("until"):
            params["until"] = x["until"]
        return params

    # trades: the report itself ("the Nuggets are trading Aaron Gordon ... to the
    # Clippers for Rui Hachimura ..."), or a trade read before ("grade the Aaron
    # Gordon trade", "who won the Gordon trade")
    if has(r"\btrad(e|es|ed|ing)\b|\bdeal\b|\bsend(s|ing)?\b"):
        from engine import trades as T
        if has(r"\bfor\b") and has(r"\bto\b") and T.parse(question):
            return "trade", {"text": question}
        if x["players"] and has(r"\b(grade|graded|who won|won|winner|winners|analy[sz]e|break ?down|breakdown|evaluate|thoughts on|how good)\b.*\btrade\b"):
            return "trade", {"players": x["players"]}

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
    # "at 36" is the year each was 36 ("Curry vs LeBron at 36"), "by / through 36"
    # everything up to then; but honors at an age are what they'd won by then
    # ("LeBron vs Kobe championships at 25")
    at_age = x["through_age"] if x["through_age"] is not None else x["age"]
    if len(x["players"]) >= 2 and (at_age is not None or has(r"\bsame age\b|\bsame point\b|\bat this age\b")):
        params = {"players": x["players"], "stats": stats or ["pts", "reb", "ast"]}
        if at_age is not None:
            params["age"] = at_age
        honors = [kind for kind, pattern in (
            ("title", r"\b(championships?|titles?|rings?)\b"),
            ("finals_mvp", r"\bfinals mvps?\b"),
            ("mvp", r"(?<!finals )\bmvps?\b"),
            ("dpoy", r"\bdpoy\b|\bdefensive player of the year\b"),
            ("all_defensive", r"\ball defensive\b|\ball defense\b"),
            ("all_nba", r"\ball nba\b"),
            ("all_star", r"\ball stars?\b")) if has(pattern)]
        if honors:
            params["honors"] = honors
        if x["age"] is not None and x["through_age"] is None and not honors:
            params["exact"] = True
        return "compare_at_age", params

    # injuries across the league: "which teams have the biggest injury problems?",
    # "most injured teams", "Raptors injuries"
    if not player and has(r"\binjur(y|ies|ed)\b|\bbanged up\b|\bshorthanded\b|\bhealth(iest|y)?\b") and (
            x["team"] or has(r"\b(which|what|most|biggest|worst|teams|league|who)\b")):
        params = {"team": x["team"]} if x["team"] and len(x["teams"]) == 1 else {}
        return "injuries", params

    # playmaking: "Cooper Flagg playmaking", "Haliburton passing"
    if player and len(x["players"]) == 1 and has(r"\b(playmak\w*|passing|passer|facilitat\w*|setting up teammates|creat\w* for (others|teammates))\b"):
        params = {"player": player}
        if x["season"]:
            params["season"] = x["season"]
        return "playmaking", params

    # shooting in full: "Cooper Flagg shooting", "how is Flagg shooting this season"
    # (a named percentage, "Flagg field goal percentage", stays a plain average)
    if player and len(x["players"]) == 1 and has(r"\bshoot(ing|er)\b") and not has(
            r"\b(percentage|pct|%|field goal|fg|free throw|ft|three|3 ?pt|3 point|corner|rim|paint|mid ?range|where|vs|versus|"
            r"turnaround|jumper|buzzer|clutch|career|record|playoffs?|streak|games?|points?)\b") \
            and (not stats or stats == ["fg_pct"]):
        params = {"player": player}
        if x["season"]:
            params["season"] = x["season"]
        return "shooting", params

    # scoring explosions: "is Scottie Barnes breaking out?", "why is Barnes scoring
    # more", "Barnes scoring jump"; no player: "who's breaking out this season?"
    if len(x["players"]) <= 1 and (player or not has(r"\bwhy is\b")) and has(
            r"\bbreak(ing)? ?out\b|\bbreakouts?\b|\bscoring (jump|explosion|surge|leap|spike)\b|"
            r"\bwhy is \w+.*\bscoring (more|so much)\b|\bscoring more\b|\bbiggest (scoring )?jumps?\b"):
        params = {"player": player} if player else {}
        if x["season"]:
            params["season"] = x["season"]
        return "breakout", params

    # games missed: "Haliburton injury history", "how many games has Embiid missed"
    if player and len(x["players"]) == 1 and has(
            r"\binjur(y|ies) history\b|\bgames? (he )?(missed|missing)\b|\bmissed games\b|\bhas \w+ missed\b|"
            r"\b(availability|durability|durable|injury prone|how healthy)\b"):
        return "availability", {"player": player}

    # how much runs through him and what it costs: "Luka usage and turnovers",
    # "Luka workload", "Luka turnover rate"
    if player and len(x["players"]) == 1 and has(
            r"\b(usage|usg)\b.*\bturnovers?\b|\bturnovers?\b.*\b(usage|usg)\b|\bturnover (rate|percentage|pct)\b|"
            r"\b(workload|work load|ball dominan\w*|heliocentric|burden|carrying the load)\b"):
        params = {"player": player}
        if x["season"]:
            params["season"] = x["season"]
        return "usage", params

    # Basketball-Reference advanced stats: "best mvp seasons by PER", "LeBron
    # career win shares", "highest BPM season", "Jokic VORP 2023". "PER" counts
    # in capitals, or "per" not followed by game / minute / 36 / possession / shot.
    adv = _advanced_stat(question, text)
    if adv and not has(r"\b(playoffs?|postseason)\b"):
        params = {"stat": adv}
        if player:
            params["player"] = player
        elif not x["season"] and not has(r"\b(ever|all time|alltime|career|careers|history|historic\w*|of all time|since|mvps?|seasons?)\b"):
            # "highest usage rate" means this season; "best seasons by PER" or "ever" means all of them
            x["season"] = CURRENT_SEASON
        if has(r"(?<!finals )\bmvps?\b"):
            params["mvp"] = True
        if x["season"]:
            params["season"] = x["season"]
        if has(r"\b(lowest|worst)\b"):
            params["ascending"] = True
        if x["limit"]:
            params["limit"] = x["limit"]
        return "advanced_stats", params

    # defense: "LeBron defensive stats", "Wemby defense", "best defenders this
    # season", "best defensive seasons ever", "best defensive player of all time"
    if has(r"\bdefen[cs]e\b|\bdefensive\b|\bdefenders?\b") and not has(r"\b(playoffs?|postseason)\b") \
            and not has(r"\bdefensive (rebound\w*|boards?)\b") and len(x["players"]) <= 1:
        params = {}
        if player:
            params["player"] = player
            if has(r"\bcareer\b"):
                params["career"] = True
        elif x["team"]:
            params["team"] = x["team"]
        elif has(r"\b(all time|ever|of all time|history|career)\b") and not has(r"\bseasons?\b"):
            params["kind"] = "all_time"
        elif has(r"\bseasons\b|\bseason ever\b|\bever\b"):
            params["kind"] = "seasons"
        else:
            params["kind"] = "season"
        if x["season"] and not params.get("career"):
            params["season"] = x["season"]
        if x["limit"]:
            params["limit"] = x["limit"]
        return "defense", params

    # playoff runs: "best playoff campaigns", "greatest postseason runs by true
    # shooting", "LeBron's best playoff run", "best Finals runs"
    if has(r"\b(playoffs?|postseason|post season|finals runs?)\b") and (
            has(r"\b(best|greatest|top|most efficient|highest|dominant|runs?|campaigns?)\b")
            or (player and has(r"\b(stats|numbers|per)\b"))):
        by = ("ts_pct" if has(r"\btrue shooting\b|\bts\b|\befficien") else
              "game_score" if has(r"\bgame score\b") else
              "pts_pg" if has(r"\b(scoring|points|ppg)\b") and not has(r"\bper\b") else "per")
        params = {"by": by}
        if player:
            params["player"] = player
        if has(r"\bfinals\b") and not has(r"\bconference finals\b"):
            params["finals"] = True
        if x["season"]:
            params["season"] = x["season"]
        return "playoff_campaigns", params

    # a team's background: "what do the Lakers struggle with?", "Lakers strengths
    # and weaknesses", "why do the Lakers lose?", "what are the Nuggets good at?"
    if x["team"] and not player and len(x["teams"]) == 1 and has(
            r"\b(struggl\w*|weakness\w*|weak spots?|strengths?|good at|bad at|excel\w*|identity|profile|"
            r"what makes|why (do|does|are|is|did) .*\b(lose|losing|lost|win|winning|good|bad|struggling))\b"):
        return "team_profile", {"team": x["team"]}

    # schedules: "when do the Lakers play next", "Lakers schedule", "who do the Celtics play tonight"
    if x["team"] and not player and len(x["teams"]) == 1 and has(
            r"\b(schedule|next game|play next|playing next|next|upcoming|tonight|tomorrow|when do|when does|who do|who does)\b"):
        return "team_schedule", {"team": x["team"]}
    # two teams: the game between them if one is coming up, else their history:
    # "Lakers vs Sixers", "Lakers vs Celtics all time record", "Mavs at Sixers preview"
    if len(x["teams"]) >= 2 and not player and not has(r"\b(better|worse|greater|greatest)\b"):
        params = {"teams": x["teams"][:2]}
        factor = next((k for k, pattern in (
            ("orb_pct", r"\b(offensive )?rebound(ing|s)?\b|\bsecond chances?\b|\bboards\b"),
            ("tov_pct", r"\bball security\b|\bturnovers?\b"),
            ("ft_rate", r"\bfree throws?\b|\bgetting to the line\b"),
            ("efg", r"\bshooting\b")) if has(pattern)), None)
        if factor:
            # "Hawks offensive rebounding vs the Nuggets": the first team's offense
            params.update(focus="factor", factor=factor)
        elif has(r"\b(key stats?|stats|four factors|numbers|edge|edges|mismatch\w*|compare|comparison)\b"):
            params["focus"] = "stats"
        return "team_matchup", params

    # team records: "best-ever regular season record", "worst record this season",
    # "Lakers best record", "most wins in a season"
    if not player and not has(r"\bcoach") and (
            (has(r"\brecords?\b") and has(r"\b(best|worst|top|greatest|highest|lowest|better|worse)\b"))
            or has(r"\b(most|fewest|least) (wins|losses)\b.*\bseason\b|\bseason\b.*\b(most|fewest|least) (wins|losses)\b")):
        params = {"kind": "worst" if has(r"\b(worst|lowest|worse|fewest wins|least wins|most losses)\b")
                  else "best"}
        if x["team"]:
            params["team"] = x["team"]
        if x["season"]:
            params["season"] = x["season"]
        return "team_record", params
    # a team's form: "are the Hornets winning lately?", "Celtics win streak",
    # "how have the Bucks played recently"
    if x["team"] and not player and len(x["teams"]) == 1 and not has(r"\bwhy\b") and has(
            r"\b(recently|lately|recent|streaks?|skid|hot|cold|form|last (\d+|ten|five) games|of late|run)\b|"
            r"\b(winning|losing) (lately|recently|streak)\b|\bon a (roll|run|tear|skid)\b"):
        params = {"team": x["team"]}
        if x["season"]:
            params["season"] = x["season"]
        return "team_form", params

    # one team's season: "cavs 2008-09", "2016 warriors", "bulls 1995-96 season":
    # just a team and a season is its season in a line
    if x["team"] and not player and len(x["teams"]) == 1 and not stats \
            and not re.sub(r"\b(the|season|team|in|of|s|year|how|did|do|were|was|what|about|are|doing)\b", "",
                           _strip_team_and_season(text, x)).strip():
        return "team_record", {"kind": "season", "team": x["team"], "season": x["season"] or CURRENT_SEASON}

    # one team's record in a season: "bulls 1996 record", "Lakers record this season"
    if x["team"] and not player and not has(r"\bcoach") and has(r"\b(records?|win loss|standing)\b"):
        return "team_record", {"kind": "season", "team": x["team"],
                               "season": x["season"] or CURRENT_SEASON}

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
        if has(r"\btriple doubles?\b"):
            # "a 40-point triple-double": 10+ in rebounds and assists too (or more, if given)
            params["line"] = {"pts": max(10, line_pairs.get("pts", 10)), "reb": max(10, line_pairs.get("reb", 10)),
                              "ast": max(10, line_pairs.get("ast", 10)),
                              **{k: v for k, v in line_pairs.items() if k not in ("pts", "reb", "ast")}}
        if player:
            params["player"] = player
        if most_players:
            params["most"] = True
            # "who has the most 30-point games?" means this season, unless it
            # asks for all time
            if x["season"]:
                params["season"] = x["season"]
            elif not has(r"\b(ever|all time|alltime|career|careers|history|historically|of all time|since)\b"):
                params["season"] = CURRENT_SEASON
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
            and not stats and x["age"] is None and x["through_age"] is None:
        return "age", {"player": player}


    # two players against each other: "LeBron vs Embiid head to head"
    if len(x["players"]) == 2 and has(r"\bhead to head\b|\bh2h\b|\bagainst each other\b|"
                                      r"\bvs each other\b|\bmatch ?ups?\b|\bfaced\b|\bmeetings?\b|\bwhen .* played\b"):
        return "player_h2h", {"players": x["players"]}

    # compare: two or more players named
    if len(x["players"]) >= 2:
        # a bare "shooting" ("Curry vs Klay shooting") or "where they shoot" is the
        # shot charts side by side: where on the court, and how well from each spot
        if (has(r"\bshot charts?\b|\bshot (zones?|locations?|selection|profiles?|diet)\b|\bwhere\b.*\bshoot")
                or (stats == ["fg_pct"] and has(r"\bshooting\b")
                    and not has(r"\bfield goals?\b|\bfg\b|\bpercent|\bpct\b"))):
            params = {"players": x["players"][:2]}
            if x["season"]:
                params["season"] = x["season"]
            return "compare_shots", params
        return "compare_players", add_filters({"players": x["players"],
                                               "stats": stats or ["pts", "reb", "ast"]})

    # record against every team: "which team does LeBron lose the most to?",
    # "who has Curry beaten the most?", "LeBron record by team"
    if player and len(x["players"]) == 1 and not x["team"] and (
            has(r"\b(which|what|who)\b.*\b(team|teams|opponent)?\b.*\b(lose|loses|lost|losing|beat|beats|beaten|wins? against|owns?|struggles?)\b")
            or has(r"\b(record|losses|wins)\b.*\b(by|against|vs|versus) (each|every|all)? ?(team|teams|opponents?)\b")
            or has(r"\b(toughest|worst|best|favorite) (opponent|matchup|team to face)\b")):
        sort = ("wins" if has(r"\b(beat|beats|beaten|wins? against|owns?)\b") and not has(r"\blos") else
                "worst" if has(r"\b(toughest|worst|struggles?)\b") else
                "best" if has(r"\b(best|favorite)\b") else "losses")
        return "record_by_opponent", {"player": player, "sort": sort}

    # win-loss record: "Luka's record when he scores 40+", "Curry's record vs the Lakers"
    # "how much / how often do the Warriors win when Curry ...", "do the Warriors win more when ..."
    win_when = has(r"\bhow (much|often) (do|does|did)\b.*\bwin\b|\b(do|does|did)\b.*\bwin (more|less)?\s*when\b"
                   r"|\bwin(s|ning)? (percentage |pct |% )?when\b")
    if player and len(x["players"]) == 1 and (
            win_when or has(r"\b(record|win loss|win percentage|win pct|win %)\b|\bhow many (wins|games did \w+ win)\b")):
        params = {"player": player}
        conditions = game_conditions()
        if conditions:
            params["conditions"] = conditions
        # a team named without "vs/against" is his own team: "Warriors record
        # when Curry takes 10 threes" is Golden State's record, not games against it
        own = x["team"] and not has(r"\b(vs|versus|against|facing|face|faced|playing|play|plays|played|over|beat|beats|beating)\b")
        params = add_filters(params, opponent=not own)
        if own:
            params["team"] = x["team"]
        return "record", params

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
        params = {"player": player, "stats": stats or ["pts", "reb", "ast"]}
        for key in ("age", "through_age"):
            if x[key] is not None:
                params[key] = x[key]
        return "career_stat", params

    # counting games: "how many 30 point games", "how many triple doubles", and the
    # short forms "SGA 40-point games", "Jokic triple doubles", "Luka games with 30+"
    counting = has(r"\bhow many\b|\bnumber of\b|\bcount\b|\bhow often\b|\bever\b|\btimes\b")
    short_form = (has(r"\b(games|nights)\b|\b(triple|double)[- ]?doubles\b")
                  and not has(r"\b(average|averages|avg|per game|ppg|rpg|apg|percent|percentage|rate|share)\b"))
    if player and (x["pairs"] or triple_double or double_double) and (counting or short_form):
        conditions = game_conditions()
        if conditions:
            params = add_filters({"player": player, "conditions": conditions})
            if has(r"\b(playoffs?|postseason)\b"):
                params["playoffs"] = True        # "LeBron 50-point playoff games"
            return "game_count", params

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
    # "best free throw shooters" / "best three point shooters" / "best shooters": percentages
    if not player and has(r"\bshooters?\b") and has(r"\b(best|top|great\w*|most efficient)\b"):
        stats = (["ft_pct"] if has(r"\bfree throw") else ["fg3_pct"] if has(r"\b(three|3)") else
                 ["fg_pct"] if has(r"\bfield goal") else ["ts_pct"])
        params = {"stat": stats[0]}
        if stats[0] != "ts_pct":
            params["min"] = {"fg3a" if stats[0] == "fg3_pct" else "fta" if stats[0] == "ft_pct" else "fga":
                             100 if stats[0] == "fg3_pct" else 75 if stats[0] == "ft_pct" else 200}
        if x["team"]:
            params["team"] = x["team"]
        return "league_leaders", params
    if not player and stats and not single_game and has(r"\b(who|leads?|leaders?|leading|top|most|highest|lowest|fewest|best|leaderboards?|rankings?|ranked)\b"):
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
    # ("LeBron at age 20" or "Kawhi Leonard this season" with no stat named is
    # his line then too)
    # (a bare season only when nothing else in the question went unread: "LeBron's
    # salary this season" isn't a stat line)
    if player and (stats or has(r"\b(averag\w*|numbers|stats|statline|line|doing)\b")
                   or (len(x["players"]) == 1 and (x["age"] is not None or x["through_age"] is not None))
                   or (len(x["players"]) == 1 and x["seasons"]
                       and not unread_words(question, "player_averages"))):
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
            wins = dict(conn.execute("SELECT coach, SUM(wins) FROM coach_stints GROUP BY coach"))
    except sqlite3.Error:
        wins = {}
    COACH_WINS.clear()
    COACH_WINS.update(wins)
    full = {normalize(n): n for n in wins}
    # a surname two coaches share goes to the one with far more wins ("Kerr" is
    # Steve, 618, not Johnny, 93); otherwise it stays ambiguous
    by_last = {}
    for k, v in full.items():
        words = [w for w in k.split() if w not in ("jr", "sr", "ii", "iii", "iv")]
        if len(words) > 1:   # "Wes Unseld Jr." is "unseld", never "jr"
            by_last.setdefault(words[-1], []).append(v)
    last = {}
    for key, names in by_last.items():
        names.sort(key=lambda n: -(wins.get(n) or 0))
        if len(names) == 1 or (wins.get(names[0]) or 0) >= 3 * (wins.get(names[1]) or 0):
            last[key] = names[0]
    for word in NOT_NAMES | STOPWORDS:
        last.pop(word, None)
    return full, last


COACH_WINS = {}       # coach -> career regular-season wins, filled by _coach_names
FAMOUS_COACH_WINS = 300   # a coach this successful is who "Phil Jackson's record" means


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
    if not (keyword or firing):
        # without "coach", a name counts for a record question, never with a stat
        # condition ("Kidd's record when he scores 20" is about his playing days):
        # coaches who never played ("Popovich record", by surname too, unless a
        # player has that surname), and coaches famous for coaching (300+ wins:
        # "Phil Jackson record", "Kerr record") even though they played
        if x["stats"] or x["pairs"] or not has(r"\b(records?|win loss|wins|winning)\b"):
            return None
        full_players, last_players = _name_tables()
        names = []
        for n in _find_coaches(x["text"], True):
            famous = (COACH_WINS.get(n) or 0) >= FAMOUS_COACH_WINS
            surname_only = not re.search(rf"\b{re.escape(normalize(n))}\b", x["text"])
            if famous or (normalize(n) not in full_players
                          and not (surname_only and normalize(n).split()[-1] in last_players)):
                names.append(n)
        if not names:
            return None
    else:
        names = _find_coaches(x["text"], True)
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


ADVANCED_WORDS = [
    ("ws_48", r"\bws ?48\b|\bwin shares per 48\b"),
    ("ows", r"\boffensive win shares\b|\bows\b"),
    ("dws", r"\bdefensive win shares\b|\bdws\b"),
    ("ws", r"\bwin shares?\b|\bws\b"),
    ("obpm", r"\bobpm\b|\boffensive (box plus minus|bpm)\b"),
    ("dbpm", r"\bdbpm\b|\bdefensive (box plus minus|bpm)\b"),
    ("bpm", r"\bbpm\b|\bbox plus minus\b"),
    ("vorp", r"\bvorp\b|\bvalue over replacement\b"),
    ("ts_pct", r"\btrue shooting\b|\bts\b"),
    ("usg_pct", r"\busage( rate)?\b|\busg\b"),
    ("per", r"\bplayer efficiency( rating)?\b"),
]


def _advanced_stat(question, text):
    """The advanced stat a question names, or None."""
    for stat, pattern in ADVANCED_WORDS:
        if re.search(pattern, text):
            return stat
    units = r"(?!\s*(game|games|minute|minutes|36|100|possession|possessions|shot|shots|night|48|cent))"
    if re.search(r"\bPER\b" + units, question) or re.search(
            r"\b(by|best|highest|top|lowest|worst|career|his|their|whose|in|the|a|and|average|avg)\s+per\b"
            + units, text):
        return "per"
    return None


def _projection_key(has):
    if has(r"\b82 0\b|\bundefeated\b|\bunbeaten\b|\bperfect (regular )?season\b|\bwin (all|every) 82\b"):
        return "team_perfect"
    if has(r"\b0 82\b|\bwinless\b|\blose (all|every) 82\b|\bwithout (a|winning a) (win|game)\b"):
        return "team_winless"
    # "best/worst record ever" alone is a look-up (team_record); it's a projection
    # only when the question looks ahead ("will a team ever beat 73-9?")
    ahead = has(r"\b(will|when|again|ever be|chance|chances|likely|until|could|would|beat|break)\b")
    if has(r"\bworse than 9\b|\b[0-8] (wins|win)\b.*\bseason\b") or (
            ahead and has(r"\b9 73\b|\bworst record\b")):
        return "team_worst"
    if has(r"\b7[4-9] (wins|games)\b|\bwin 7[4-9]\b|\bbeat 73\b") or (
            ahead and has(r"\b73 9\b|\bbest record\b")):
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
    "advanced_stats": {"per", "player", "efficiency", "rating", "win", "shares", "share", "ws", "48",
                       "offensive", "defensive", "ows", "dws", "bpm", "obpm", "dbpm", "box", "plus",
                       "minus", "vorp", "value", "over", "replacement", "true", "shooting", "ts",
                       "usage", "usg", "rate", "best", "top", "highest", "lowest", "worst", "greatest",
                       "seasons", "season", "mvp", "mvps", "career", "by", "ever", "all", "time",
                       "in", "the", "of", "what", "whats", "is", "was", "who", "has", "had", "a",
                       "most", "leaders", "leader", "his"},
    "playoff_campaigns": {"playoff", "playoffs", "postseason", "post", "season", "finals", "best",
                          "greatest", "top", "most", "efficient", "highest", "dominant", "run",
                          "runs", "campaign", "campaigns", "by", "per", "true", "shooting", "ts",
                          "game", "score", "scoring", "points", "ppg", "ever", "all", "time",
                          "stats", "numbers", "in", "the", "of", "what", "were", "was", "a",
                          "efficiency", "history", "nba", "deep"},
    "injuries": {"which", "what", "teams", "team", "have", "has", "the", "biggest", "worst", "most", "injury", "injuries",
                 "injured", "problems", "problem", "issues", "league", "who", "is", "are", "banged", "up", "shorthanded",
                 "health", "healthy", "healthiest", "report", "hit", "hardest", "by"},
    "playmaking": {"playmaking", "playmaker", "passing", "passer", "facilitating", "facilitator", "setting", "up",
                   "teammates", "creating", "creation", "for", "others", "this", "season", "how", "is", "his", "good"},
    "shooting": {"shooting", "shooter", "how", "is", "his", "this", "season", "good", "a", "the", "been"},
    "team_form": {"are", "is", "the", "winning", "losing", "recently", "lately", "recent", "streak", "streaks", "skid",
                  "hot", "cold", "form", "last", "ten", "five", "games", "of", "late", "run", "on", "a", "roll", "tear",
                  "how", "have", "has", "played", "playing", "been", "doing", "win", "loss", "they", "in", "their"},
    "breakout": {"is", "breaking", "break", "out", "breakout", "breakouts", "scoring", "jump", "explosion", "surge",
                 "leap", "spike", "why", "more", "so", "much", "biggest", "jumps", "who", "whos", "s", "this", "season",
                 "having", "a", "season", "he"},
    "availability": {"injury", "injuries", "history", "games", "game", "missed", "missing", "has", "he", "how", "many",
                     "availability", "durability", "durable", "prone", "healthy", "his"},
    "usage": {"usage", "usg", "rate", "and", "turnovers", "turnover", "percentage", "pct", "workload", "work", "load",
              "ball", "dominant", "dominance", "heliocentric", "burden", "carrying", "the", "this", "season", "his"},
    "team_profile": {"what", "do", "does", "did", "the", "struggle", "struggles", "struggling", "with",
                     "weakness", "weaknesses", "weak", "spot", "spots", "strength", "strengths", "and",
                     "good", "bad", "at", "excel", "excels", "identity", "profile", "makes", "why",
                     "are", "is", "lose", "losing", "lost", "win", "winning", "so", "games", "s", "they"},
    "team_schedule": {"schedule", "next", "game", "games", "play", "plays", "playing", "upcoming",
                      "tonight", "tomorrow", "when", "do", "does", "who", "the", "is", "are", "against",
                      "what", "whats", "s"},
    "team_matchup": {"vs", "versus", "against", "at", "and", "all", "time", "record", "records", "history",
                     "key", "stats", "stat", "four", "factors", "numbers", "edge", "edges", "mismatch",
                     "offensive", "rebounding", "rebounds", "rebound", "second", "chances", "chance",
                     "boards", "ball", "security", "turnovers", "turnover", "free", "throws", "throw",
                     "getting", "line", "shooting",
                     "mismatches", "compare", "comparison",
                     "head", "to", "preview", "matchup", "game", "tonight", "series", "the", "s",
                     "who", "wins", "won", "win", "has", "more", "lead", "leads", "between", "of"},
    "compare_shots": {"vs", "versus", "and", "shooting", "shot", "shots", "chart", "charts", "zones", "zone",
                      "locations", "location", "selection", "profile", "profiles", "diet", "where", "do",
                      "does", "they", "shoot", "from", "on", "the", "court", "compare", "comparison", "s"},
    "trade": {"trade", "trades", "traded", "trading", "deal", "grade", "graded", "who", "won", "winner",
              "winners", "analyze", "analyse", "break", "down", "breakdown", "evaluate", "thoughts", "on",
              "the", "how", "good", "was", "is", "a", "an", "of", "for", "to", "and"},
    "defense": {"defense", "defence", "defensive", "defender", "defenders", "stats", "numbers", "best",
                "top", "greatest", "who", "is", "are", "the", "this", "season", "seasons", "ever", "all",
                "time", "of", "history", "career", "player", "players", "in", "nba", "league", "his", "s",
                "how", "good", "what", "were", "was", "rating", "ratings", "team", "teams"},
    "record_by_opponent": {"which", "what", "who", "team", "teams", "opponent", "opponents", "does", "do",
                           "did", "has", "have", "lose", "loses", "lost", "losing", "beat", "beats", "beaten",
                           "win", "wins", "against", "own", "owns", "struggle", "struggles", "most", "the",
                           "to", "record", "losses", "by", "each", "every", "all", "vs", "versus",
                           "toughest", "worst", "best", "favorite", "matchup", "face", "his", "s"},
    "player_h2h": {"vs", "versus", "against", "head", "to", "h2h", "each", "other", "matchup", "matchups",
                   "faced", "meeting", "meetings", "when", "played", "and", "record", "the", "s"},
    "team_record": {"best", "worst", "top", "greatest", "highest", "lowest", "better", "worse",
                    "record", "records", "ever", "all", "time", "regular", "season", "seasons",
                    "nba", "history", "team", "teams", "franchise", "most", "fewest", "least",
                    "wins", "losses", "in", "a", "the", "of", "what", "whats", "who", "which",
                    "has", "had", "have", "is", "was", "single", "one", "win", "loss",
                    "standing", "did", "do", "does", "go", "went", "finish", "finished"},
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
               "triple", "double", "doubles", "how", "much", "often", "do", "does", "did",
               "more", "less", "winning", "takes", "take", "took", "taking", "shoots", "shot",
               "shooting", "attempts", "attempted", "launches", "hoists", "fires", "puts", "up",
               "makes", "made", "hits", "has", "have", "scores", "scored", "gets", "plays"},
    "streak": {"streak", "streaks", "longest", "straight", "consecutive", "row",
               "triple", "double", "doubles"},
    "recent_games": {"last", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "fifteen", "twenty", "lately", "recently", "recent", "played", "playing", "few",
                     "past", "latest", "previous", "night", "outing"},
    "age": {"old", "born", "birthday", "age"},
    "big_game": {"triple", "double", "doubles", "rare", "common", "often", "unusual", "remarkable", "special", "anyone",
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
    "game_count": {"playoff", "playoffs", "postseason", "times", "often", "ever", "number", "count", "triple", "double",
                   "doubles"},
    "best_season": {"greatest"},
    "league_leaders": {"leading", "leaderboard", "leaderboards", "rankings", "ranking", "ranked",
                       "shooters", "shooter", "best", "top", "free", "throw", "throws", "three",
                       "point", "field", "goal", "efficient", "great", "greatest"},
    "discipline": {"technical", "technicals", "tech", "techs", "foul", "fouls", "flagrant",
                   "flagrants", "ejected", "ejection", "ejections", "eject", "thrown", "out",
                   "most", "leads", "lead", "leader", "leaders", "league", "who", "has", "have",
                   "been", "gotten", "got", "picked", "up", "player", "players"},
    "compare_players": {"compare", "comparison"},
    "compare_at_age": {"compare", "comparison", "same", "age", "point", "at", "this", "by",
                       "through", "before", "thru", "of", "championships", "championship",
                       "titles", "title", "rings", "ring", "won", "win", "how", "many",
                       "had", "have", "mvp", "mvps", "finals", "all", "nba", "star", "stars",
                       "teams", "team", "selections", "awards", "honors", "and", "defensive",
                       "defense", "dpoy", "player", "year", "of", "the"},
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
    question = _date_range(question)[2]      # a date phrase is read, not skipped
    named, cleaned = _season_mentions(question)
    text = normalize(cleaned if named else question)
    _, _, text = _ages(text)   # "at 20", "by age 25": read by _extract as age filters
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
