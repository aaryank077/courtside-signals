"""Rule-based question parser: plain-English question -> (category, params).

No LLM and no network calls. It finds the pieces of a question with word
lists and patterns (player, team, stats, numbers, season, filters), then tries
the rules in RULES in order; the first whose function returns params picks the
category. Each rule is registered with @rule(category, words=...), next to the
words it reads. The params dict is what engine.handlers.follow_query expects.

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
    # "blocks 7 shots" is 7 blocks, not 7 shot attempts
    text = re.sub(r"\bblock(?:s|ed|ing)?\s+(\d+\s*\+?|\d+ or more|at least \d+)\s+shots\b", r"\1 blocks", text)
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
    # a surname current players share goes to the one with far more career
    # points, counting long retired careers too ("Edwards" is Anthony, not
    # Kessler; "Bryant" is Kobe); otherwise it stays ambiguous ("Murray":
    # Jamal and Dejounte both have long careers)
    for key, names in _shared_surnames().items():
        pick = _dominant(names)
        if pick:
            last[key] = pick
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


def _dominant(names):
    """The player a shared surname means, or None. A current player wins if he
    has 3x the career points of every other current player; a retired one only
    if he has 3x the best current player's ("Bryant" is Kobe, "Edwards" is
    Anthony, not the retired James)."""
    current = [(pts, n) for pts, n, active in names if active] + [(0, None)]
    retired = [(pts, n) for pts, n, active in names if not active] + [(0, None)]
    if retired[0][0] >= DOMINANT_MIN_PTS and retired[0][0] >= 3 * current[0][0]:
        return retired[0][1]
    if current[0][0] >= DOMINANT_MIN_PTS and current[0][0] >= 3 * current[1][0]:
        return current[0][1]
    return None


@lru_cache(maxsize=1)
def _shared_surnames():
    """{surname: [(career points, full name, active), ...] most first} for
    surnames two or more current players share, with notable retired players
    (8,000+ points) of that surname added."""
    points = _career_points()
    active = roster.get_active_players()
    counts = Counter(normalize(p["last_name"]) for p in active)
    out = {}
    for p in active:
        key = normalize(p["last_name"])
        if counts[key] > 1:
            out.setdefault(key, {})[p["full_name"]] = (points.get(p["id"], 0), True)
    for pid, name in _notable_players().items():
        key = normalize(name.split()[-1])
        if key in out:
            out[key].setdefault(name, (points.get(pid, 0), False))
    return {k: sorted(((pts, n, a) for n, (pts, a) in v.items()), reverse=True) for k, v in out.items()}


@lru_cache(maxsize=1)
def _ambiguous_names():
    """{surname: [full names]} for surnames several players could mean and none
    dominates ("murray": Jamal, Dejounte). Words in NOT_NAMES are left out."""
    _, last = _name_tables()
    # current players first, then retired, each by career points
    return {k: [n for _, n, a in sorted(names, key=lambda t: (not t[2], -t[0]))]
            for k, names in _shared_surnames().items()
            if k not in last and k not in NOT_NAMES | STOPWORDS}


@lru_cache(maxsize=1)
def _surname_teams():
    """{full name: (team now, every team he's played for)} for the players in
    _shared_surnames; the team now is None for someone not playing this season."""
    import sqlite3
    from engine.handlers import DB_PATH
    wanted = {n for names in _shared_surnames().values() for _, n, _ in names}
    ids = {p["id"]: p["full_name"] for p in roster.get_players() if p["full_name"] in wanted}
    current, out = roster.current_season(), {}
    try:
        conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
        try:
            for pid, name in ids.items():
                rows = conn.execute("SELECT substr(matchup, 1, 3), season_id, game_date FROM games WHERE player_id = ?", (pid,)).fetchall()
                if not rows:
                    continue
                last = max(s for _, s, _ in rows)
                months = "Oct Nov Dec Jan Feb Mar Apr May Jun Jul Aug Sep".split()
                now = max((r for r in rows if r[1] == last), key=lambda r: (months.index(r[2][:3]) if r[2][:3] in months else 0, r[2]))[0]
                out[name] = (now if pid in current else None, {t for t, _, _ in rows})
        finally:
            conn.close()
    except sqlite3.Error:
        return {}
    return out


def _by_team(text, covered, teams):
    """A shared surname with a team right beside it ("Thompson, Pistons",
    "the Pistons' Thompson") is that team's player, however famous another one
    is: [(position, full name)], the covered positions, and the teams that only
    said who (not an opponent). "Thompson vs Pistons" has a word between them,
    so it's left alone."""
    names, used = [], []
    for m in re.finditer(r"[a-z]+", text) if teams else ():
        shared = _shared_surnames().get(m.group())
        span = set(range(m.start(), m.end()))
        if not shared or span & covered or m.group() in NOT_NAMES | STOPWORDS:
            continue
        near = [f for f in teams if f["start"] - m.end() == 1 or m.start() - f["end"] == 1]
        beside = {f["value"] for f in near}
        # most career points first, so Jalen before Jaylin; a retired player counts for any team he was on
        fits = [n for _, n, active in shared for now, ever in [_surname_teams().get(n, (None, set()))]
                if (now in beside if active else ever & beside)]
        if fits:
            names.append((m.start(), fits[0]))
            covered = covered | span
            now, ever = _surname_teams()[fits[0]]
            used += [f for f in near if f["value"] == now or f["value"] in ever]
    return names, covered, used


def news_players(text):
    """Players named in a headline. A surname alone means someone playing now,
    and with teams in the headline, someone on one of them ("Thompson scores 22
    as Rockets beat Suns" is Amen). A shared surname nobody there fits is
    dropped: no name beats the wrong one."""
    names, _, _ = _find_players(text)
    teams, out = {f["value"] for f in _find_phrases(text, set())[0] if f["kind"] == "team"}, []
    for name in names:
        surname = normalize(name).split()[-1]
        shared = _shared_surnames().get(surname)
        if shared and normalize(name) not in text and normalize(name) not in _nicknamed(text):
            playing = [n for _, n, active in shared if active]
            here = [n for n in playing if _surname_teams().get(n, (None,))[0] in teams] if teams else []
            if teams and _surname_teams():
                name = name if name in here else here[0] if len(here) == 1 else None
            elif name not in playing:
                name = None
        if name and name not in out:
            out.append(name)
    # a surname no one owns ("Murray's 40 lifts Nuggets"): the only one on a team it names
    for word in re.findall(r"[a-z]+", text) if teams else ():
        here = [n for n in _ambiguous_names().get(word, []) if _surname_teams().get(n, (None,))[0] in teams]
        if len(here) == 1 and not any(normalize(n).split()[-1] == word for n in out):
            out.append(here[0])
    return out


def _nicknamed(text):
    """Players in the text by nickname ("Klay", "KD"), normalized."""
    return {normalize(f["value"]) for f in _find_phrases(text, set())[0] if f["kind"] == "player"}


DOMINANT_MIN_PTS = 5000   # a shared surname needs a real career behind it to mean one player


def _career_points():
    """{player_id: career regular-season points}, from career_totals."""
    import sqlite3
    from engine.handlers import DB_PATH
    try:
        conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
        try:
            return dict(conn.execute("SELECT player_id, pts FROM career_totals WHERE pts IS NOT NULL"))
        finally:
            conn.close()
    except sqlite3.Error:
        return {}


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
    teamed, covered, used = _by_team(text, covered, [f for f in found if f["kind"] == "team"])
    found = [f for f in found if f not in used]
    names += teamed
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
    question = re.sub(r"(?i)\bchristmas(?: day)?\b", "Dec 25", question)
    question = re.sub(r"(?i)\bnew year[’']?s(?: day)?\b", "Jan 1", question)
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


# games his team won or lost: "in wins", "in losses", "wins vs losses"
RESULT_WIN = r"\bin (his |their |team )?(wins|victories)\b|\b(wins|win) (vs|versus|and|or) loss(es)?\b"
RESULT_LOSS = r"\bin (his |their |team )?(losses|defeats)\b|\b(wins|win) (vs|versus|and|or) loss(es)?\b|\bvs losses\b"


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
    last_ = re.search(r"\blast (season|year)\b|\b(vs|versus|than|to) last\b(?! (game|games|night|few|\d))", text)
    compared = re.search(r"\b(vs|versus|compared|compare|than)\b", text)
    # every season mentioned, in order: "this season vs last season" -> two
    seasons = list(dict.fromkeys(named + ([CURRENT_SEASON] if this_ else [])
                                 + ([last_season] if last_ else [])))
    if len(seasons) == 1 and last_ and compared and not named:
        seasons = [CURRENT_SEASON, last_season]  # "compared to last year"
    season = seasons[0] if seasons else None

    age, through_age, text = _ages(text)

    players_found, found, covered = _find_players(text)
    ambiguous = None
    for m in re.finditer(r"[a-z]+", text):
        options = _ambiguous_names().get(m.group())
        if options and not set(range(m.start(), m.end())) & covered:
            ambiguous = (m.group().title(), options)
            break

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

    wins, losses = re.search(RESULT_WIN, text), re.search(RESULT_LOSS, text)
    result = "split" if wins and losses else "W" if wins else "L" if losses else None

    return {"text": text, "players": players_found,
            "player": players_found[0] if players_found else None,
            "team": teams[0] if teams else None,
            "teams": list(dict.fromkeys(teams)),
            "season": season, "seasons": seasons, "stats": stats, "pairs": pairs,
            "limit": limit, "home_away": home_away, "age": age, "through_age": through_age,
            "since": since, "until": until, "result": result, "ambiguous": ambiguous}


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
                         r"shot quality|hot zones?|where does \w+( \w+){0,3} (score|shoot)|"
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


class Question:
    """One question being parsed: the pieces _extract found, plus helpers the
    rules share. Rules read it and return params, or None to pass."""

    def __init__(self, question):
        self.question = question
        self.x = x = _extract(question)
        self.text, self.player, self.stats = x["text"], x["player"], x["stats"]
        self.players, self.team, self.teams = x["players"], x["team"], x["teams"]
        self.ambiguous = x["ambiguous"]

    def has(self, pattern):
        return re.search(pattern, self.text) is not None

    def one_player(self):
        """Exactly one player named."""
        return bool(self.player) and len(self.players) == 1

    def lone_team(self):
        """One team named and no player."""
        return bool(self.team) and not self.player and len(self.teams) == 1

    def filters(self, params, opponent=True):
        """The filters most game-log questions share: opponent, season, home or
        away, wins or losses, age, dates."""
        x = self.x
        if opponent and x["team"]:
            params["opponent"] = x["team"]
        for key in ("season", "result", "since", "until"):
            if x.get(key):
                params[key] = x[key]
        if x["home_away"] in ("home", "away"):
            params["home_away"] = x["home_away"]
        for key in ("age", "through_age"):
            if x[key] is not None:
                params[key] = x[key]
        return params

    def game_conditions(self):
        """Per-game thresholds: "30-point games", "10+ assists", triple-doubles."""
        conditions, _ = _thresholds(self.x["pairs"])
        if self.has(r"\btriple doubles?\b"):
            # approximation: nearly every triple-double is points/rebounds/assists
            conditions.update({"pts": 10, "reb": 10, "ast": 10})
        elif self.has(r"(?<!triple )\bdouble doubles?\b"):
            conditions["double_double"] = True  # 10+ in two of pts/reb/ast/stl/blk
        return conditions


class Rule:
    def __init__(self, category, fn, words):
        self.category, self.fn, self.words = category, fn, frozenset(words.split())

    def __repr__(self):
        return f"Rule({self.category}: {self.fn.__name__})"


# Every rule, in the order they're tried: the first that returns params wins.
# Order matters where questions overlap; the comment on a rule says what it
# must come before. A rule's words are the ones it reads, so unread_words
# doesn't count them as skipped when that category answers.
SINGLE_GAME = (r"\b(career highs?|in (a|one) game|single game|in a night|one night)\b"
               r"|\b(highest|best|biggest|top) (scoring )?(game|games|night|nights|performance|performances)\b")


RULES = []


def rule(category, words=""):
    def register(fn):
        RULES.append(Rule(category, fn, words))
        return fn
    return register


def parse(question):
    """Return (category, params) for a question, or ("unknown", {})."""
    q = Question(question)
    if q.ambiguous:
        # "Herro vs Murray": guessing which Murray would answer a different question
        name, options = q.ambiguous
        return "ambiguous", {"name": name, "options": options}
    for r in RULES:
        params = r.fn(q)
        if params is not None:
            return r.category, params
    return "unknown", {}


# ---------------------------------------------------------------- rules


# ---------------------------------------------------------------- teams (engine/team_facts.py)
# First, because "which team ..." and "Hawks home record" are easily read as
# something nearby. Each needs words that make it plainly about a team.

TEAMISH = r"\b(teams?|franchises?)\b"
MONTHS_IN = r"\bin (january|february|march|april|october|november|december)\b"
FILTER_WORDS = ("a above after against and are at away back backs below by close decided december january february march april october november east eastern five "
                "fewer from game games good home in less losing on or overtime ot points possession road second than the to under vs versus west western "
                "winning teams team night nights when wins losses win loss conference one tight inside bad over")
TEAM_WORDS = ("all allow allowed allows allowing an average averages averaging be best better biggest by did do does each ever every fast fastest few fewest for franchise franchises get "
              "gets give gives giving good had has have highest hold holds how in is it league least less low lowest made make makes many me more most nba number of on "
              "opponent opponents opposing over per play played playing plays put puts rank ranked ranking rankings score scored scores scoring season seasons shoot shooting shoots shot "
              "since slow slowest tell that their them they time to top up was were what whats which who whose with worst year years history")
SPECIAL_STATS = (       # words a fan uses for a team, before the plain stat names
    (r"\bnet rating\b", "net"), (r"\b(offensive rating|best offense|worst offense|top offense|offenses?)\b", "ortg"),
    (r"\bdefensive rating\b", "drtg"), (r"\b(pace|fastest|slowest|tempo)\b", "pace"), (r"\b(point|scoring) (differential|margin)\b|\baverage margin\b|\bplus minus\b", "margin"),
    (r"\beffective (field goal|fg)\b|\befg\b", "efg_pct"), (r"\btrue shooting\b", "ts_pct"),
    (r"\bopponents?\b.*\b(three|3) ?(point|pt|p)?\b|\b(three|3) point defense\b", "opp_fg3_pct"), (r"\bopponents?\b.*\b(field goal|shooting|fg)\b", "opp_fg_pct"),
    (r"\bpoints? (allowed|against)\b|\ballow\w*\b.*\bpoints?\b|\bpoints?\b.*\ballow\w*\b|\bgives? up\b.*\bpoints?\b", "opp_pts"),
    (r"\b(fouls?)\b", "pf"), (r"\bscores? the (most|fewest|least)\b", "pts"), (r"\bshoots?\b.*\b(from three|from deep|(the )?threes?|(three|3) point\w*)\b", "fg3_pct"),
    (r"\bshoots? (the )?(best|worst)\b", "fg_pct"))
FROM_VOCAB = {"pts", "reb", "oreb", "dreb", "ast", "stl", "blk", "tov", "fg3m", "fg3a", "fgm", "fga", "ftm", "fta", "fg_pct", "fg3_pct", "ft_pct"}


def _team_filters(q):
    """The situations a team's games can be narrowed to."""
    f, x = {}, q.x
    if q.has(r"\b(at home|home (games?|records?|wins?|losses))\b"):
        f["home_away"] = "home"
    elif q.has(r"\b(on the road|(road|away) (games?|records?|wins?|losses))\b"):
        f["home_away"] = "away"
    if q.has(r"\b(close|tight|one possession) games?\b|\bdecided by\b"):
        f["close"] = True
    if q.has(r"\bovertimes?\b|\bot\b"):
        f["overtime"] = True
    if q.has(r"\bback to backs?\b"):
        f["back_to_back"] = True
    if q.has(r"\b(winning teams?|good teams?|(above|over) 500)\b"):
        f["quality"] = "winning"
    elif q.has(r"\b(losing teams?|bad teams?|(below|under) 500)\b"):
        f["quality"] = "losing"
    m = re.search(r"\b(?:vs|versus|against) (?:the )?(west|east)(?:ern)?\b", q.text)
    if m:
        f["conference"] = m.group(1)
    m = re.search(MONTHS_IN, q.text)
    if m:
        f["month"] = MONTHS[m.group(1)]
    for key in ("since", "until"):
        if x.get(key) and x[key] != "trade":
            f[key] = x[key]
    if len(q.teams) == 2:
        f["opponent"] = q.teams[1]
    return f


def _team_stat_of(q):
    for pattern, stat in SPECIAL_STATS:
        if q.has(pattern):
            return stat
    return next((s for s in q.stats if s in FROM_VOCAB), None)


SITUATIONS = (MONTHS_IN + r"|\b(on )?back to backs?\b|\b(vs|versus|against) (the )?(west|east)(ern conference)?\b"
              r"|\b(vs|versus|against) ((winning|good|losing|bad) teams?|teams? (above|over|below|under) 500)\b")
EVER = r"\b(ever|all time|in (nba |league |franchise |team )?history|of all time)\b"


@rule("team_streak", words="a biggest consecutive current ever games has have history in is long longest losing lost of row season straight streak streaks the team teams what whats win winning wins won worst by franchise all time nba league had skid s their")
def _team_streak(q):
    """"Longest winning streak ever", "Hawks longest losing streak", "longest win streak this season"."""
    if q.player or not q.has(r"\b(streaks?|consecutive (wins|losses)|straight (wins|losses)|skid)\b") or not q.has(r"\b(longest|biggest|worst|most|consecutive|straight)\b") \
            or not q.has(r"\b(win|wins|winning|won|los\w+|lost|skid)\b") or len(q.teams) > 1:
        return None
    return {**({"team": q.team} if q.team else {}), **({"season": q.x["season"]} if q.x["season"] else {}), "result": "L" if q.has(r"\b(los\w+|lost|skid)\b") else "W", "ever": True}


@rule("team_game", words=TEAM_WORDS + " a against blowout blowouts beat biggest defeat game games largest lopsided loss losses margin night one points single team teams the victory win wins by")
def _team_game(q):
    """"Most points by a team in a game", "Hawks most threes in a game", "biggest blowout this season"."""
    if q.player or len(q.teams) > 1:
        return None
    big = q.has(r"\b(biggest|largest|most lopsided|worst) (win|wins|victory|loss|losses|defeat|blowouts?|margin of victory)\b|\bbiggest margin\b")
    if big:
        params = {"stat": "margin", "least": bool(q.has(r"\b(loss|losses|defeat)\b"))}
        if params["least"] and not q.team:
            params["least"] = False           # the league's biggest loss is its biggest win
    else:
        stat = _team_stat_of(q)
        if stat not in FROM_VOCAB | {"opp_pts"} or stat.endswith("_pct") or not q.has(SINGLE_GAME) or not (q.has(TEAMISH) or (q.team and not q.has(r"\b(player|by a|who)\b"))) \
                or not q.has(r"\b(most|fewest|least|lowest|highest)\b"):
            return None
        params = {"stat": stat, "least": bool(q.has(r"\b(fewest|least|lowest)\b"))}
    if q.team:
        params["team"] = q.team
    if q.x["season"]:
        params["season"] = q.x["season"]
    f = _team_filters(q)
    return {**params, **({"filters": f} if f else {})}


@rule("team_rare", words=TEAM_WORDS + " a common game games happen happened happens in night often one point points rare scores team teams this times unusual")
def _team_rare(q):
    """"How rare is a 150-point team game?", "how often do teams make 25 threes?"."""
    if q.player or len(q.teams) > 1 or not (q.has(TEAMISH) or q.team) or not q.has(r"\b(how (rare|common|often|unusual|many times)|has (a|any) team ever|ever)\b"):
        return None
    line = {s: v for kind, s, v in q.x["pairs"] if kind == "stat" and s in ("pts", "reb", "ast", "stl", "blk", "fg3m", "tov")}
    if len(line) != 1:
        return None
    (stat, n), = line.items()
    return {"stat": stat, "n": n, **({"team": q.team} if q.team else {})}


RUN_WINDOWS = [(r"\b(21st|twenty first|this) century\b", lambda m: (2001, None)), (r"\b(20th|twentieth|last) century\b", lambda m: (None, 2000)),
               (r"\b(?:the )?((?:19|20)\d0)s\b", lambda m: (int(m[1]), int(m[1]) + 9))]


def _playoff_years(q):
    """{"from", "to"}: the playoffs, by calendar year, that a question's dates cover."""
    since, until = q.x.get("since"), q.x.get("until")
    late = lambda d: int(d[5:7]) > 6                 # after the Finals
    if since or until:
        if not all(re.match(r"\d{4}-\d\d", d) for d in (since, until) if d):
            return None                              # "since the trade"
        return {**({"from": int(since[:4]) + late(since)} if since else {}), **({"to": int(until[:4]) - (not late(until))} if until else {})}
    for pattern, years in RUN_WINDOWS:
        m = re.search(pattern, q.text)
        if m:
            a, b = years(m)
            return {**({"from": a} if a else {}), **({"to": b} if b else {})}
    return {}


@rule("playoff_runs", words="a all best by century champ champion champions championship ever fewest first for greatest had has have history in is least lost losses loss most nba of on playoff playoffs postseason "
      "record records run runs since single team teams that the time title to twenty 21st 20th twentieth last this went what whats which who winner winners with won worst year years did do how many s was were season their lose games")
def _playoff_runs(q):
    """"Fewest playoff losses in the 21st century", "best playoff record ever", "Warriors 2017 playoff record"."""
    if q.player or q.stats or len(q.teams) > 1 or q.has(r"\bcoach") or not q.has(r"\b(playoffs?|postseason|(champions?|title) (run|losses))\b|\blosses by a (champion|title winner)\b"):
        return None
    if q.x["home_away"] or q.has(r"\b(home|road|away|close|overtime|row|straight|round|finals|series|consecutive)\b"):
        return None
    if q.team:
        ask = q.has(r"\b(records?|loss(es)?|lost|lose|run)\b") and not q.has(r"\b(since|last|ever|all time|history)\b")
        return {"kind": "one", "team": q.team, "season": q.x["season"]} if ask and q.x["season"] else None
    losses = q.has(r"\b(loss(es)?|lost|lose)\b")
    if losses and q.has(r"\b(fewest|least|most)\b"):
        kind = "most" if q.has(r"\bmost\b") else "fewest"
    elif q.has(r"\b(best|greatest|worst)\b.*\b(records?|runs?)\b"):
        kind = "worst" if q.has(r"\bworst\b") else "best"
    else:
        return None
    years = _playoff_years(q)
    return None if years is None or (q.x["season"] and not years) else {"kind": kind, **years}


@rule("team_history", words="a all appearance appearances banner banners been best by championship championships chip chips did do ever final finals franchise franchises has have history how in is it last make made many most nba of often playoff playoffs "
      "postseason record records reach reached recent ring rings s season seasons since team teams the their they time times title titles to was went what whats when which who win winner winners winning won worst year years ago each")
def _team_history(q):
    """Titles, Finals and playoff trips, and a franchise's best and worst seasons."""
    if q.player or len(q.teams) > 1 or q.has(r"\bcoach") or q.x["season"]:
        return None
    won = q.has(r"\b(championships?|titles?|rings?|banners?|chips?)\b") or (q.team and q.has(r"\bwin it all\b"))
    if won and q.team:
        return {"kind": "titles", "team": q.team}
    if won and q.has(r"\b(by (team|franchise)|which (team|franchise)|(team|franchise) with|who has|most)\b"):
        return {"kind": "titles_all"}
    if not q.team:
        return None
    if q.has(r"\b(nba )?finals\b") and not q.has(r"\bconference finals\b") and q.has(r"\b(last|when|appearances?|how many|been|history|ever|made|make|reach\w*)\b"):
        return {"kind": "last_finals", "team": q.team}
    if q.has(r"\b(playoffs?|postseason)\b") and not q.has(r"\bcontend|\bbuilt\b|\bwill\b"):
        if q.has(r"\b(last|when|recent)\b"):
            return {"kind": "last_playoffs", "team": q.team}
        if q.has(r"\b(records?|history|appearances?|how many|all time|wins)\b"):
            years = _playoff_years(q)
            return None if years is None else {"kind": "playoffs", "team": q.team, **years}
    m = re.search(r"\b(best|greatest|worst) (season|year|team)s?\b", q.text)
    if m:
        return {"kind": "worst_season" if m.group(1) == "worst" else "best_season", "team": q.team}
    return None


@rule("franchise_leaders", words="a all career ever for franchise game games greatest has have history in is lead leader leaders leading most of player played s scorer scorers team the time top who whos with by record")
def _franchise_leaders(q):
    """"Hawks all-time leading scorer", "who has the most assists in Lakers history", "most games for the Spurs"."""
    if not q.lone_team() or q.has(SINGLE_GAME) or not q.has(r"\b(all time|career|franchise|history|ever)\b|\bmost games (played )?(for|with)\b|\bplayed the most games\b"):
        return None
    if not q.has(r"\b(lead\w*|most|top|who|scorers?|greatest)\b") or q.has(TEAMISH + r".*\b(win|wins|losses)\b"):
        return None
    stat = next((s for s in q.stats if s in ("pts", "reb", "ast", "stl", "blk", "fg3m", "oreb", "dreb", "ftm", "fgm")), None)
    if not stat and q.has(r"\bgames\b"):
        stat = "games"
    return {"team": q.team, "stat": stat} if stat else None


@rule("roster", words="a are current do does for has have in is lineup list me of on people play player players plays roster s show squad team the their this who whos season")
def _roster(q):
    if not q.lone_team() or q.stats or not q.has(r"\b(roster|squad|lineup|who (is|are|plays?) (for|on)|players (on|for))\b"):
        return None
    return {"team": q.team}


@rule("last_game", words="a are did do final game games happened how in is last latest lose loss lost most nba night of play played recent result results s score scores the their they to was what whats who win winner winners won yesterday yesterdays nights")
def _last_game(q):
    """"Did the Hawks win?", "Hawks last game", "who won last night?"."""
    if q.player or q.stats and not q.has(r"\bscores?\b") or len(q.teams) > 1 or q.x["season"]:
        return None
    if q.team and q.has(r"\b(last|latest|most recent) (game|night|result|score)\b|\bdid the \w+( \w+)? (win|lose)\b|\blast nights?\b|\byesterday\b"):
        return {"team": q.team}
    if not q.team and q.has(r"\b(last nights?|yesterdays?)\b") and q.has(r"\b(won|win|scores?|results?|games?|happened)\b"):
        return {}
    return None


@rule("ages", words="a are average age ages how in is league nba old oldest player players roster s team teams the this what whats which who whos youngest season")
def _ages_rule(q):
    if q.player or q.has(r"\ball (nba|star)\b") or not q.has(r"\b(youngest|oldest|how old|average age)\b") or q.stats or q.x["pairs"]:
        return None
    if q.team or q.has(TEAMISH + r"|\broster\b"):
        return {"who": "team", "oldest": not q.has(r"\byoungest\b"), **({"team": q.team} if q.team else {})}
    return {"who": "player", "oldest": not q.has(r"\byoungest\b")} if q.has(r"\bplayers?\b|\bwho\b") and q.has(r"\b(youngest|oldest)\b") else None


@rule("team_split", words=TEAM_WORDS + " " + FILTER_WORDS + " a at record records s standing this")
def _team_split(q):
    """A record in a situation: "Hawks road record", "best record in January ever", "Celtics record in overtime"."""
    if q.player or q.has(r"\bcoach|\bplayoffs?\b|\bchristmas\b") or not q.has(r"\b(records?|how (do|did|are|have|good))\b") or q.stats:
        return None
    f = _team_filters(q)
    if len(q.teams) > 1 and set(f) == {"opponent"} or not f:
        return None                             # two teams and nothing else is their matchup
    if set(f) <= {"since", "until"} and not q.has(r"\brecords?\b"):
        return None
    params = {"filters": f}
    if q.team:
        params["team"] = q.team
    elif not q.has(r"\b(best|worst|which|top)\b"):
        return None
    if q.has(r"\bworst\b"):
        params["worst"] = True
    if q.x["season"]:
        params["season"] = q.x["season"]
    elif q.has(EVER) or f.get("since") or f.get("until"):
        params["ever"] = True
    return params


@rule("team_rank", words=TEAM_WORDS + " " + FILTER_WORDS + " deep defense defenses defensive differential effective field foul fouls goal margin minus net offense offenses offensive pace percentage plus point rating ratings scorer shooters tempo three true turn turnovers this")
def _team_rank(q):
    """"Which team shoots the best from three?", "best offense ever", "worst net rating this season"."""
    if q.player or q.team or q.has(SINGLE_GAME):
        return None
    stat = _team_stat_of(q)
    if q.has(r"\b(best|worst|top) defenses?\b"):
        stat = "drtg"
    named = q.has(r"\b(which|what|best|worst|top) (nba )?(team|teams|franchise)\b|\b(by|of) a team\b|\bteams? (with|that|to|has|have)\b|\bby team\b|\bteam\b")
    if not stat or not (named or stat in ("ortg", "net", "pace") or q.has(r"\b(best|worst|top) (offenses?|defenses?)\b")):
        return None
    if not q.has(r"\b(best|worst|top|most|fewest|least|highest|lowest|fastest|slowest|which|leads?|better)\b"):
        return None
    params = {"stat": stat}
    if q.has(r"\b(most|highest|fastest)\b"):
        params["most"] = "most"
    elif q.has(r"\b(fewest|least|lowest|slowest)\b"):
        params["most"] = "least"
    elif q.has(r"\bworst\b"):
        params["worst"] = True
    if q.x["season"]:
        params["season"] = q.x["season"]
    elif q.has(EVER):
        params["ever"] = True
    f = _team_filters(q)
    return {**params, **({"filters": f} if f else {})}


@rule("team_stat", words=TEAM_WORDS + " " + FILTER_WORDS + " deep defense defensive differential effective field foul fouls goal margin minus net offense offensive pace percentage plus point rating s tempo three true yearly this stats")
def _team_stat(q):
    """One team's number: "Hawks three point percentage", "Hawks pace by season"."""
    if q.player or not q.team or len(q.teams) > 2 or q.has(r"\b(who|lead\w*|player|players|scorers?|passers?|rebounders?|without|key stats|coach\w*|bench|starters|quarter|half|paint|playoffs?|struggl\w*|good at|bad at|weak\w*|strengths?|why)\b") \
            or q.has(SINGLE_GAME) or q.x["pairs"]:
        return None
    if len(q.teams) == 2 and not q.has(r"\b(per game|average|percentage|points|allowed)\b"):
        return None
    stat = _team_stat_of(q)
    if not stat and q.has(r"\bdefense\b") and q.has(r"\b(by season|each season|every season)\b"):
        stat = "drtg"
    if not stat or q.has(r"\brebounding\b|\bball security\b|\bshooting vs\b") and len(q.teams) == 2:
        return None
    if q.has(r"\b(flagrants?|technicals?|techs?)\b"):
        return None
    params = {"team": q.team, "stat": stat}
    if q.has(r"\b(by|each|every|per) (season|year)\b|\bover the years\b|\byear by year\b|\bseason by season\b|" + EVER):
        params["by_season"] = True
    elif q.x["season"]:
        params["season"] = q.x["season"]
    f = _team_filters(q)
    if stat == "drtg" and not f and set(params) == {"team", "stat"}:
        return None                     # the defense answer says more about this season's
    return {**params, **({"filters": f} if f else {})}


# ---------------------------------------------------------------- players, from the same tables

@rule("playoff_averages", words="a all and average averaged averages averaging career did do does double final finals for game games has have he his how in is many much nba number numbers of per playoff playoffs postseason s season stat stats the time vs against what whats against was were line")
def _playoff_averages(q):
    """"LeBron playoff stats", "Jokic rebounds in the Finals", "Curry 2016 playoffs points"."""
    finals = q.has(r"\b(nba )?finals\b") and not q.has(r"\bconference finals\b|\bfinals mvps?\b")
    if not q.one_player() or not (finals or q.has(r"\b(playoffs?|postseason|post season)\b")) or q.game_conditions() or q.has(SINGLE_GAME):
        return None
    if q.has(r"\b(best|greatest|top|worst|most efficient|highest|dominant|runs?|campaigns?|record|streak|true shooting|per|ts|games? with|how many games|titles?|championships?)\b") and not q.has(r"\bper game\b"):
        return None
    if not (q.stats or q.has(r"\b(stats|averag\w*|numbers|line)\b")):
        return None
    params = {"player": q.player, "stats": q.stats}
    if finals:
        params["finals"] = True
    if q.x["season"]:
        params["season"] = q.x["season"]
    if q.team:
        params["opponent"] = q.team
    return params


@rule("playoff_leaders", words="a all by career ever for has have history in leader leaders leading made most nba of player playoff playoffs postseason scored scorer scorers the time top total who whos with record")
def _playoff_leaders(q):
    """"Who has the most playoff points ever", "all-time playoff assists leaders"."""
    if q.player or q.team or not q.stats or q.has(SINGLE_GAME + r"|\bin (a|one) playoff game\b") or q.x["season"] or not q.has(r"\b(playoffs?|postseason)\b") or not q.has(r"\b(most|lead\w*|top|record)\b"):
        return None
    stat = q.stats[0]
    return {"stat": stat} if stat in ("pts", "reb", "ast", "stl", "blk", "fg3m") else None


@rule("player_record", words="a all best by ever for game games has have highest history in is made many most nba of one performance player playoff playoffs postseason record s scored scoring season single the this time top was what whats who whos with last year")
def _player_record(q):
    """The most of something in one game: "most blocks in a game ever", "most points in a playoff game"."""
    if q.player or not q.has(SINGLE_GAME + r"|\bin (a|one) playoff game\b") or not q.stats or q.x["pairs"] or q.has(TEAMISH) or len(q.teams) > 1:
        return None
    stat = q.stats[0]
    if stat not in ("pts", "reb", "ast", "stl", "blk", "fg3m", "oreb", "dreb", "ftm", "fgm", "tov") or not q.has(r"\b(most|highest|record|best|top)\b"):
        return None
    params = {"stat": stat}
    if q.has(r"\b(playoffs?|postseason)\b"):
        params["playoffs"] = True
    if q.team:
        params["team"] = q.team
    if q.x["season"]:
        params["season"] = q.x["season"]
    return params


@rule("game_search", words="a all and any at by ever game games had has have he his how in least many most nba no of or plus player players point scored season since the this time times which who with without zero 0 but least")
def _game_search(q):
    """"30 points and 0 turnovers", "Curry games with 30 points and no turnovers"."""
    none = [s for word, s in re.findall(r"\b(0|zero|no|without a|without any) (turnovers?|assists?|rebounds?|threes?|3 pointers?|steals?|blocks?|fouls?|free throws?)\b", q.text)]
    if not none or len(q.players) > 1:
        return None
    key = {"turnover": "tov", "assist": "ast", "rebound": "reb", "three": "fg3m", "3 pointer": "fg3m", "steal": "stl", "block": "blk", "foul": "pf", "free throw": "ftm"}
    none = [key[re.sub(r"s$", "", s)] for s in none]
    conditions = {k: v for k, v in q.game_conditions().items() if v and k not in none and k != "double_double"}
    if not conditions:
        return None
    return {"conditions": conditions, "none": none, **({"player": q.player} if q.player else {}), **({"team": q.team} if q.team else {}), **({"season": q.x["season"]} if q.x["season"] else {})}


@rule("without",
      words=(
       "a and are been best better did do does doing done fare game games go good has have how in is lose "
       "losing much of often play played playing record records team teams the their they well were when "
       "win winning wins with without worse"))
def _without(q):
    """A team in the games a player missed: "Lakers without Luka", "how do the
    Spurs do without Wemby", "Warriors with and without Curry"."""
    m = re.search(r"\bwithout\b\s*", q.text)
    if not m or not q.one_player() or q.stats or q.x["pairs"]:
        return None
    if 0 not in _find_players(q.text[m.end():])[2]:      # "without a turnover"
        return None
    params = {"player": q.player}
    if q.team:
        params["team"] = q.team
    if q.x["season"]:
        params["season"] = q.x["season"]
    return params


@rule("power_rankings",
      words=(
       "a an are april at best better built can contender contenders contending deep do favorite favorites finals for go going in injuries "
       "injury injured is make most nba now of playoff playoffs power postseason prone rank ranked ranking rankings real risk risks "
       "run should team teams the their this title to who whos will win year season"))
def _power_rankings(q):
    """Our playoff-minded team ranking: "power rankings", "are the Celtics real
    contenders?", "Spurs injury risk", "best playoff team"."""
    if q.player or q.x["season"] not in (None, CURRENT_SEASON) or len(q.teams) > 1:
        return None
    if q.has(r"\bpower rankings?\b|\b(title|real|championship|finals) contend\w*\b|\bcontend(ers?|ing)\b|\bbuilt for (the )?(playoffs?|postseason|april)\b"
             r"|\bbest playoff teams?\b|\binjury (risks?|prone)\b"):
        return {"team": q.team} if q.team else {}
    return None


@rule("season_wins",
      words=(
       "50 55 60 65 70 a about are at be break by can chance chances could do does finish games get go going happen have hit how in is "
       "it least likely many more of on or over pace predicted projected projection projections reach record regular s season "
       "should surpass team teams than the their they this to top total up will win wins with would"))
def _season_wins(q):
    """This season's win totals: "Will the Spurs win 60 games?", "how many games will the Lakers win?"."""
    if q.player or q.has(r"\bcoach|\bevery?\b|\blast\b|\bstreak\b") or q.x["season"] not in (None, CURRENT_SEASON) or len(q.teams) > 1:
        return None
    ahead = q.has(r"\b(will|can|could|would|should|going to|likely|chances?|projected|projections?|predicted|on pace)\b")
    if not ahead or not q.has(r"\bwins?\b|\bbreak\b") or not (q.team or q.has(r"\bprojected wins\b|\bwin projections?\b")):
        return None
    m = re.search(r"\b(5\d|6\d|7\d)\b", q.text)
    return {k: v for k, v in (("team", q.team), ("mark", int(m.group(1)) if m else None)) if v}


@rule("clutch",
      words=(
       "a are at best clutch close do does game games good has have how in is late leader leaders league leads makes minutes most "
       "nba player players point points rank ranking rankings s scorer scorers scoring season shot shots shooting stats the "
       "this time top what which who whos"))
def _clutch(q):
    """"Who's the most clutch player this season?", "Luka clutch stats"."""
    if not q.has(r"\bclutch\b") or q.team or len(q.x["players"]) > 1 or q.x["season"] not in (None, CURRENT_SEASON):
        return None
    return {"player": q.player} if q.player else {}


@rule("award_race",
      words=(
       "a and are award awards best candidate candidates dpoy defensive favorite favorites for front frontrunner in is lead leader leaders "
       "leading most mvp now of player power race rank ranked ranking rankings right runner season should the there this top valuable "
       "vote voting who whos will win winner winning wins year"))
def _award_race(q):
    """"MVP race", "who should win MVP this season?", "DPOY rankings"."""
    if q.team or q.has(r"\b(most|many|times|won|all time|ever|last|oldest|youngest|finals)\b.*\bmvps?\b|\bfinals mvp\b|\bmvps\b") \
            and not q.has(r"\bmost valuable\b") or q.x["season"] not in (None, CURRENT_SEASON) or len(q.x["players"]) > 1:
        return None
    if not q.has(r"\b(race|rankings?|ranked|rank|ladder|candidates?|frontrunner|front runner|favorites?|leading|leader|will win|should win|who wins)\b"):
        return None
    award = "dpoy" if q.has(r"\bdpoy\b|\bdefensive player\b") else "mvp" if q.has(r"\bmvp\b|\bmost valuable\b") else None
    if not award:
        return None
    return {"award": award, **({"player": q.player} if q.player else {})}


@rule("former_teams",
      words=(
       "a against all average averages been club clubs did do does ex facing faced former games had has have how in is "
       "lose losing lost much often old played playing plays ppg points previous prior record records s "
       "scoring stats team teams the they time versus vs was well what when win wins winning won"))
def _former_teams(q):
    """"LeBron's record against his former teams", "how does Durant do vs his old teams?"."""
    if not q.one_player() or not q.has(r"\b(former|old|ex|previous|prior)( \w+)? (teams?|clubs?)\b") \
            or not q.has(r"\b(against|vs|versus|facing|faced|playing|plays|played|face|beat)\b") or q.x["pairs"]:
        return None
    params = {"player": q.player}
    if q.x["season"]:
        params["season"] = q.x["season"]
    if q.team:
        params["team"] = q.team
    return params


@rule("expansion",
      words=(
       "a after all are been best better cities city did do does ever every expansion fare few first franchise "
       "franchises good has have history how in inaugural is its long move moved moving nba new of record records "
       "relocate relocated relocating relocation season seasons start started take team teams the their they time "
       "to was well were what win wins winning worst year years"))
def _expansion(q):
    """"How do expansion teams do in their first season?", "how do relocated teams do?"."""
    if q.player or q.team or not q.has(r"\bteams?\b|\bfranchises?\b"):
        return None
    if q.has(r"\brelocat\w*\b|\bteams? (that |who )?(move|moved)\b"):
        return {"kind": "relocated"}
    return {} if q.has(r"\bexpansion\b") else None


@rule("christmas",
      words=(
       "a been champion champions christmas day dec ever finalist finalists finals game games had happened has have how "
       "an chance chances chip championship does do often likely odds snubbed title win wins make makes reach to for "
       "didn didnt get got without miss missed left off t play receive received who which season teams team "
       "in is many matchup matchups nba of often on played rematch rematches the there they was were with"))
def _christmas(q):
    """"How many Finals rematches have been played on Christmas?"."""
    # "Christmas" has been read as "Dec 25" by now (_date_range)
    if q.player or q.team or not (q.has(r"\bchristmas\b|\bdec(ember)? 25\b") and q.has(r"\bfinals?\b|\brematch\w*\b|\bfinalists?\b|\b(title|championship|chip)\b")):
        return None
    if q.has(r"\b(often|likely|chances?|odds|snubbed)\b"):
        return {"kind": "odds"}
    if q.has(r"\bfinalists?\b") and not q.has(r"\brematch"):
        return {"kind": "finalists"}
    return {}


@rule("series_recap",
      words=(
       "against and beat between champion championship decide decided did final finals for game games go happened how "
       "in is it last lost nba of playoff playoffs recap s series summary the title versus vs was what whats who why "
       "win winner won year years"))
def _series_recap(q):
    """"What decided the 2026 Finals?", "2016 finals recap", "who won last
    year's finals?", "Knicks vs Spurs playoff recap"."""
    if q.player or q.stats or q.has(r"\bconference\b|\bmvps?\b|\bmost\b|\bwill\b"):
        return None
    finals = q.has(r"\bfinals\b")
    if not q.has(r"\b(recap|decided?|summary|what happened|who won|winner)\b|\bhow did\b.*\bwin\b"):
        return None
    params = {}
    m = re.search(r"\b(19[4-9]\d|20\d\d)\b(?! \d\d\b)", q.text)       # "2016 finals": played in 2016
    if m:
        y = int(m.group(1)) - 1
        params["season"] = f"{y}-{str(y + 1)[-2:]}"
    elif q.x["season"] and not q.has(r"\blast (year|season)\b") and q.x["season"] != CURRENT_SEASON:
        params["season"] = q.x["season"]
    if len(q.teams) == 2 and (finals or q.has(r"\bplayoffs?\b")):
        return {**params, "teams": q.teams[:2], **({"finals": True} if finals else {})}
    return params if finals and not q.teams else None


@rule("trade",
      words=(
       "a an analyse analyze and break breakdown deal down evaluate for good grade graded how is "
       "of on the thoughts to trade traded trades trading was who winner winners won"))
def _trade(q):
    """The report itself ("the Nuggets are trading Aaron Gordon ... to the Clippers
    for Rui Hachimura ..."), or a trade read before ("grade the Aaron Gordon
    trade", "who won the Gordon trade")."""
    if not q.has(r"\btrad(e|es|ed|ing)\b|\bdeal\b|\bsend(s|ing)?\b"):
        return None
    from engine import trades as T
    if q.has(r"\bfor\b") and q.has(r"\bto\b") and T.parse(q.question):
        return {"text": q.question}
    if q.players and q.has(r"\b(grade|graded|who won|won|winner|winners|analy[sz]e|break ?down|breakdown|"
                           r"evaluate|thoughts on|how good)\b.*\btrade\b"):
        return {"players": q.players}
    return None


@rule("projection",
      words=(
       "0 100 50 73 74 82 9 a again all an anyone are average averages averaging be beat beats "
       "best break breaks can chance chances could do does ever every finish finishes game games "
       "go goes going how in is likely long lose loses nba night of per perfect point points "
       "possible ppg probability pts record regular score scores season seasons see somebody "
       "someone team teams than the there to unbeaten undefeated until we when will win winless "
       "wins worse worst would years"))
def _projection(q):
    """Long-run projections: "will a team go 82-0?", "when will a team beat
    73-9?", "will anyone score 100 in a game again?", "will anyone average 50 again?"."""
    key = _projection_key(q.has)
    return {"key": key} if key else None


@rule("discipline",
      words=(
       "been eject ejected ejection ejections flagrant flagrants foul fouls got gotten has have "
       "lead leader leaders leads league most out picked player players tech technical "
       "technicals techs thrown up who"))
def _discipline(q):
    """"most technical fouls this season", "how many techs does Draymond have?",
    "who has been ejected the most?" (ESPN counts; nba_api only has personal fouls)."""
    if not q.has(r"\btechnicals?\b|\btechs?\b|\bflagrants?\b|\beject(ed|ion|ions|s)?\b|\bthrown out\b"):
        return None
    stat = ("flagrant" if q.has(r"\bflagrants?\b")
            else "ejections" if q.has(r"\beject|\bthrown out\b") else "tech")
    params = {"stat": stat}
    if q.player:
        params["player"] = q.player
    elif q.team:
        params["team"] = q.team
    return params


@rule("compare_at_age",
      words=(
       "age all and at awards before by championship championships compare comparison defense "
       "defensive dpoy finals had have honors how many mvp mvps nba of player point ring rings "
       "same selections star stars team teams the this through thru title titles win won year"))
def _compare_at_age(q):
    """Before all_nba, which "all nba" and "all star" would trigger. "Wemby vs
    Wilt at the same age", "LeBron vs Kobe championships at 25" (through age
    25), "Jordan and Kobe by age 30". "at 36" is the year each was 36, "by /
    through 36" everything up to then; but honors at an age are what they'd won
    by then."""
    x = q.x
    at_age = x["through_age"] if x["through_age"] is not None else x["age"]
    if len(q.players) < 2 or (at_age is None and not q.has(r"\bsame age\b|\bsame point\b|\bat this age\b")):
        return None
    params = {"players": q.players, "stats": q.stats or ["pts", "reb", "ast"]}
    if at_age is not None:
        params["age"] = at_age
    honors = [kind for kind, pattern in (
        ("title", r"\b(championships?|titles?|rings?)\b"),
        ("finals_mvp", r"\bfinals mvps?\b"),
        ("mvp", r"(?<!finals )\bmvps?\b"),
        ("dpoy", r"\bdpoy\b|\bdefensive player of the year\b"),
        ("all_defensive", r"\ball defensive\b|\ball defense\b"),
        ("all_nba", r"\ball nba\b"),
        ("all_star", r"\ball stars?\b")) if q.has(pattern)]
    if honors:
        params["honors"] = honors
    if x["age"] is not None and x["through_age"] is None and not honors:
        params["exact"] = True
    return params


@rule("injuries",
      words=(
       "are banged biggest by hardest has have health healthiest healthy hit injured injuries "
       "injury is issues league most problem problems report shorthanded team teams the up what "
       "which who worst"))
def _injuries(q):
    """Injuries across the league: "which teams have the biggest injury
    problems?", "most injured teams", "Raptors injuries"."""
    if q.player or not q.has(r"\binjur(y|ies|ed)\b|\bbanged up\b|\bshorthanded\b|\bhealth(iest|y)?\b"):
        return None
    if not (q.team or q.has(r"\b(which|what|most|biggest|worst|teams|league|who)\b")):
        return None
    return {"team": q.team} if q.team and len(q.teams) == 1 else {}


@rule("playmaking",
      words=(
       "creating creation facilitating facilitator for good his how is others passer passing "
       "playmaker playmaking season setting teammates this up"))
def _playmaking(q):
    """"Cooper Flagg playmaking", "Haliburton passing"."""
    if not (q.one_player() and q.has(r"\b(playmak\w*|passing|passer|facilitat\w*|setting up teammates|"
                                     r"creat\w* for (others|teammates))\b")):
        return None
    params = {"player": q.player}
    if q.x["season"]:
        params["season"] = q.x["season"]
    return params


@rule("shooting",
      words=(
       "a been good his how is season shooter shooting the this"))
def _shooting(q):
    """Shooting in full: "Cooper Flagg shooting", "how is Flagg shooting this
    season" (a named percentage, "Flagg field goal percentage", stays a plain average)."""
    if not (q.one_player() and q.has(r"\bshoot(ing|er)\b")) or q.has(
            r"\b(percentage|pct|%|field goal|fg|free throw|ft|three|3 ?pt|3 point|corner|rim|paint|mid ?range|where|vs|versus|"
            r"turnaround|jumper|buzzer|clutch|career|record|playoffs?|streak|games?|points?)\b"):
        return None
    if q.stats and q.stats != ["fg_pct"]:
        return None
    params = {"player": q.player}
    if q.x["season"]:
        params["season"] = q.x["season"]
    return params


@rule("breakout",
      words=(
       "a biggest break breaking breakout breakouts explosion having he is jump jumps leap more "
       "much out s scoring season so spike surge this who whos why"))
def _breakout(q):
    """Scoring explosions: "is Scottie Barnes breaking out?", "why is Barnes
    scoring more", "Barnes scoring jump"; no player: "who's breaking out this season?"."""
    if len(q.players) > 1 or (not q.player and q.has(r"\bwhy is\b")):
        return None
    if not q.has(r"\bbreak(ing)? ?out\b|\bbreakouts?\b|\bscoring (jump|explosion|surge|leap|spike)\b|"
                 r"\bwhy is \w+.*\bscoring (more|so much)\b|\bscoring more\b|\bbiggest (scoring )?jumps?\b"):
        return None
    params = {"player": q.player} if q.player else {}
    if q.x["season"]:
        params["season"] = q.x["season"]
    return params


@rule("availability",
      words=(
       "appear appeared play played availability durability durable game games has he healthy his history how injuries "
       "injury many missed missing prone injured hurt is what whats update status latest report currently right now this season "
       "when will be coming back does do get return returning any have had career all list s of the still"))
def _availability(q):
    """Games missed: "Haliburton injury history", "how many games has Embiid
    missed", "how many games has Embiid played this season"."""
    if not q.one_player():
        return None
    if q.has(r"\binjur(y|ies) history\b|\bgames? (he )?(missed|missing)\b|\bmissed games\b|\bhas \w+ missed\b|"
             r"\b(availability|durability|durable|injury prone|how healthy)\b"):
        return {"player": q.player}
    # "Curry injuries", "is Curry hurt?", "when will Curry be back?": where he stands today, then his games missed
    if q.has(r"\b(injur(y|ies|ed)|hurt)\b|\bwhen (is|will|does|do)\b.*\b(back|return(ing)?)\b") and not (
            q.stats or q.x["pairs"] or q.team or q.x.get("since") or q.x.get("until")) and q.x["season"] in (None, CURRENT_SEASON):
        return {"player": q.player, "now": True}
    # "how many games has Embiid played this season" (not "... with 30 points")
    if not q.stats and not q.x["pairs"] and not q.has(r"\b(total|career|ever)\b") and q.has(
            r"\bhow many games (has|have|did) \w+( \w+)? (played|play|appeared|appear)\b|\bgames (played|appeared)\b"):
        return {"player": q.player}
    return None


@rule("usage",
      words=(
       "and ball burden carrying dominance dominant heliocentric his load pct percentage rate "
       "season the this turnover turnovers usage usg work workload"))
def _usage(q):
    """How much runs through him and what it costs: "Luka usage and turnovers",
    "Luka workload", "Luka turnover rate"."""
    if not (q.one_player() and q.has(
            r"\b(usage|usg)\b.*\bturnovers?\b|\bturnovers?\b.*\b(usage|usg)\b|\bturnover (rate|percentage|pct)\b|"
            r"\b(workload|work load|ball dominan\w*|heliocentric|burden|carrying the load)\b")):
        return None
    params = {"player": q.player}
    if q.x["season"]:
        params["season"] = q.x["season"]
    return params


@rule("advanced_stats",
      words=(
       "48 a all best box bpm by career dbpm defensive dws efficiency ever greatest had has "
       "highest his in is leader leaders lowest minus most mvp mvps obpm of offensive over ows "
       "per player plus rate rating replacement season seasons share shares shooting the time "
       "top true ts usage usg value vorp was what whats who win worst ws"))
def _advanced_stats(q):
    """Basketball-Reference advanced stats: "best mvp seasons by PER", "LeBron
    career win shares", "highest BPM season", "Jokic VORP 2023". "PER" counts in
    capitals, or "per" not followed by game / minute / 36 / possession / shot."""
    x = q.x
    adv = _advanced_stat(q.question, q.text)
    if not adv or q.has(r"\b(playoffs?|postseason)\b"):
        return None
    params = {"stat": adv}
    season = x["season"]
    if q.player:
        params["player"] = q.player
    elif not season and not q.has(r"\b(ever|all time|alltime|career|careers|history|historic\w*|of all time|"
                                  r"since|mvps?|seasons?)\b"):
        # "highest usage rate" means this season; "best seasons by PER" or "ever" means all of them
        season = CURRENT_SEASON
    if q.has(r"(?<!finals )\bmvps?\b"):
        params["mvp"] = True
    if season:
        params["season"] = season
    if q.has(r"\b(lowest|worst)\b"):
        params["ascending"] = True
    if x["limit"]:
        params["limit"] = x["limit"]
    return params


@rule("defense",
      words=(
       "all are best career defence defender defenders defense defensive ever good greatest his "
       "history how in is league nba numbers of player players rating ratings s season seasons "
       "stats team teams the this time top was were what who"))
def _defense(q):
    """"LeBron defensive stats", "Wemby defense", "best defenders this season",
    "best defensive seasons ever", "best defensive player of all time"."""
    x = q.x
    if not q.has(r"\bdefen[cs]e\b|\bdefensive\b|\bdefenders?\b") or q.has(r"\b(playoffs?|postseason)\b") \
            or q.has(r"\bdefensive (rebound\w*|boards?)\b") or len(q.players) > 1:
        return None
    params = {}
    if q.player:
        params["player"] = q.player
        if q.has(r"\bcareer\b"):
            params["career"] = True
    elif q.team:
        params["team"] = q.team
    elif q.has(r"\b(all time|ever|of all time|history|career)\b") and not q.has(r"\bseasons?\b"):
        params["kind"] = "all_time"
    elif q.has(r"\bseasons\b|\bseason ever\b|\bever\b"):
        params["kind"] = "seasons"
    else:
        params["kind"] = "season"
    if x["season"] and not params.get("career"):
        params["season"] = x["season"]
    if x["limit"]:
        params["limit"] = x["limit"]
    return params


@rule("playoff_campaigns",
      words=(
       "a all best by campaign campaigns deep dominant efficiency efficient ever finals game "
       "greatest highest history in most nba numbers of per playoff playoffs points post "
       "postseason ppg run runs score scoring season shooting stats the time top true ts was "
       "were what"))
def _playoff_campaigns(q):
    """Playoff runs: "best playoff campaigns", "greatest postseason runs by true
    shooting", "LeBron's best playoff run", "best Finals runs"."""
    if not q.has(r"\b(playoffs?|postseason|post season|finals runs?)\b"):
        return None
    if not (q.has(r"\b(best|greatest|top|most efficient|highest|dominant|runs?|campaigns?)\b")
            or (q.player and q.has(r"\b(stats|numbers|per)\b"))):
        return None
    by = ("ts_pct" if q.has(r"\btrue shooting\b|\bts\b|\befficien") else
          "game_score" if q.has(r"\bgame score\b") else
          "pts_pg" if q.has(r"\b(scoring|points|ppg)\b") and not q.has(r"\bper\b") else "per")
    params = {"by": by}
    if q.player:
        params["player"] = q.player
    if q.has(r"\bfinals\b") and not q.has(r"\bconference finals\b"):
        params["finals"] = True
    if q.x["season"]:
        params["season"] = q.x["season"]
    return params


@rule("team_profile",
      words=(
       "and are at bad did do does excel excels games good identity is lose losing lost makes "
       "profile s so spot spots strength strengths struggle struggles struggling the they weak "
       "weakness weaknesses what why win winning with"))
def _team_profile(q):
    """A team's background: "what do the Lakers struggle with?", "Lakers
    strengths and weaknesses", "why do the Lakers lose?", "what are the Nuggets good at?"."""
    if q.lone_team() and q.has(
            r"\b(struggl\w*|weakness\w*|weak spots?|strengths?|good at|bad at|excel\w*|identity|profile|"
            r"what makes|why (do|does|are|is|did) .*\b(lose|losing|lost|win|winning|good|bad|struggling))\b"):
        return {"team": q.team}
    return None


@rule("team_schedule",
      words=(
       "against are do does game games is next play playing plays s schedule the tomorrow "
       "tonight upcoming what whats when who"))
def _team_schedule(q):
    """"when do the Lakers play next", "Lakers schedule", "who do the Celtics play tonight"."""
    if q.lone_team() and q.has(
            r"\b(schedule|next game|play next|playing next|next|upcoming|tonight|tomorrow|when do|when does|who do|who does)\b"):
        return {"team": q.team}
    return None


@rule("team_matchup",
      words=(
       "against all and at ball between boards chance chances compare comparison edge edges "
       "factors four free game getting has head history key lead leads line matchup mismatch "
       "mismatches more numbers of offensive preview rebound rebounding rebounds record records "
       "s second security series shooting stat stats the throw throws time to tonight turnover "
       "turnovers versus vs who win wins won"))
def _team_matchup(q):
    """Two teams: the game between them if one is coming up, else their history:
    "Lakers vs Sixers", "Lakers vs Celtics all time record", "Mavs at Sixers preview"."""
    if len(q.teams) < 2 or q.player or q.has(r"\b(better|worse|greater|greatest)\b"):
        return None
    params = {"teams": q.teams[:2]}
    factor = next((k for k, pattern in (
        ("orb_pct", r"\b(offensive )?rebound(ing|s)?\b|\bsecond chances?\b|\bboards\b"),
        ("tov_pct", r"\bball security\b|\bturnovers?\b"),
        ("ft_rate", r"\bfree throws?\b|\bgetting to the line\b"),
        ("efg", r"\bshooting\b")) if q.has(pattern)), None)
    if factor:
        # "Hawks offensive rebounding vs the Nuggets": the first team's offense
        params.update(focus="factor", factor=factor)
    elif q.has(r"\b(key stats?|stats|four factors|numbers|edge|edges|mismatch\w*|compare|comparison)\b"):
        params["focus"] = "stats"
    return params


@rule("team_record",
      words=(
       "a all best better did do does ever fewest finish finished franchise go greatest had has "
       "have highest history in is least loss losses lowest most nba of one record records "
       "regular season seasons single standing team teams the time top was went what whats which "
       "who win wins worse worst"))
def _team_record_best(q):
    """Team records: "best-ever regular season record", "worst record this
    season", "Lakers best record", "most wins in a season"."""
    if q.player or q.has(r"\bcoach"):
        return None
    if not ((q.has(r"\brecords?\b") and q.has(r"\b(best|worst|top|greatest|highest|lowest|better|worse)\b"))
            or q.has(r"\b(most|fewest|least) (wins|losses)\b.*\bseason\b|\bseason\b.*\b(most|fewest|least) (wins|losses)\b")):
        return None
    params = {"kind": "worst" if q.has(r"\b(worst|lowest|worse|fewest wins|least wins|most losses)\b") else "best"}
    if q.team:
        params["team"] = q.team
    if q.x["season"]:
        params["season"] = q.x["season"]
    return params


@rule("team_form",
      words=(
       "a are been cold doing five form games has have hot how in is last late lately losing "
       "loss of on played playing recent recently roll run skid streak streaks tear ten the "
       "their they win winning"))
def _team_form(q):
    """A team's form: "are the Hornets winning lately?", "Celtics win streak",
    "how have the Bucks played recently"."""
    if not q.lone_team() or q.has(r"\bwhy\b") or not q.has(
            r"\b(recently|lately|recent|streaks?|skid|hot|cold|form|last (\d+|ten|five) games|of late|run)\b|"
            r"\b(winning|losing) (lately|recently|streak)\b|\bon a (roll|run|tear|skid)\b"):
        return None
    params = {"team": q.team}
    if q.x["season"]:
        params["season"] = q.x["season"]
    return params


@rule("team_record")
def _team_season(q):
    """One team's season: "cavs 2008-09", "2016 warriors", "bulls 1995-96
    season": just a team and a season is its season in a line."""
    if not q.lone_team() or q.stats:
        return None
    rest = re.sub(r"\b(the|season|team|in|of|s|year|how|did|do|were|was|what|about|are|doing)\b", "",
                  _strip_team_and_season(q.text, q.x)).strip()
    if rest:
        return None
    return {"kind": "season", "team": q.team, "season": q.x["season"] or CURRENT_SEASON}


@rule("team_record")
def _team_season_record(q):
    """One team's record in a season: "bulls 1996 record", "Lakers record this season"."""
    if q.team and not q.player and not q.has(r"\bcoach") and q.has(r"\b(records?|win loss|standing)\b"):
        return {"kind": "season", "team": q.team, "season": q.x["season"] or CURRENT_SEASON}
    return None


@rule("coach",
      words=(
       "a active actually after against all among an are around at before best better biggest "
       "career change changes coach coached coaches coaching current did difference do does "
       "during effect effects ever fire fired fires firing firings for game games had has have "
       "head help helps his history how impact improve improved improves in is it longest loss "
       "losses lost many matter matters mid midseason most nba new now of pct percentage rate "
       "really record records season seasons serving team teams tenure tenured the their them "
       "time to today transform transformed turn turnaround versus vs was what when who win "
       "winning winningest wins with won work works worse worst"))
def _coach(q):
    """Head coaches: "Popovich's record", "winningest coaches", "do mid-season firings work?"."""
    return _coach_params(q.x, q.has)


@rule("all_nba",
      words=(
       "1st 2nd 3rd age ageing ages aging back careers earlier first getting last lasted length "
       "lengths longer made nba nowadays old older oldest second selected selection selections "
       "shorter span star stars superstar superstars team teams then third today used younger "
       "youngest"))
def _all_nba(q):
    """All-NBA / "superstars" questions (All-NBA selections stand in for superstars)."""
    return _all_nba_params(q.x, q.has) if q.has(r"\ball nba\b|\bsuperstars?\b|\bstars\b") else None


@rule("rebounding",
      words=(
       "20 anymore away big boards cause causes decline declined declining disappear disappeared "
       "disappearing dont explain fade faded fading fewer game games get go gone happened less "
       "men nights nowadays players rare rarer reason reasons rebound rebounding rebounds today "
       "went why"))
def _rebounding(q):
    """"why did 20-rebound games disappear?": the rebounding breakdown."""
    if (q.has(r"\b(why|what happened|explain|reason|reasons|cause|causes)\b")
            and ("reb" in q.stats or q.has(r"\brebound(s|ing)?\b|\bboards\b")) and not q.player):
        return {}
    return None


@rule("all_time",
      words=(
       "anyone beat beats break breaks broken catch chance chances eventually ever fall fallen "
       "falls get gets inevitable inevitably likely long odds pass passes probability rank "
       "ranked ranking ranks record records somebody someday someone surpass until where year "
       "years"))
def _all_time(q):
    """All-time career leaders and records: "will anyone beat Curry's 3PT
    record?", "who has the most career points?", "where does LeBron rank
    all-time in assists?"."""
    x, stats = q.x, q.stats
    if not stats:
        return None
    chase = q.has(r"\b(beat|beats|break|breaks|broken|pass|passes|catch|surpass|top)\b.*\brecord\b"
                  r"|\brecord\b.*\b(beat|break|broken|pass|catch|surpass|fall|falls|fallen)\b"
                  r"|\b(will|can) anyone\b")
    stat_record = (q.has(r"\brecords?\b")
                   and not q.has(r"\b(win|wins|won|loss|losses|when|w l|record vs|record against)\b"))
    all_time_list = q.has(r"\ball time\b") or (
        not q.player and q.has(r"\bcareer\b") and q.has(r"\b(most|leaders?|leads|who)\b"))
    if not (chase or stat_record or all_time_list):
        return None
    params = {"stat": stats[0]}
    if chase:
        params["chase"] = True
        # named players ride along: the handler drops the record holder and answers
        # for a challenger ("what are the odds Wemby beats LeBron's record?")
        named = q.players or ([q.player] if q.player else [])
        if named:
            params["players"] = list(named)
        # "when will someone break it?": anyone, ever, not today's challengers
        if q.has(r"\b(how many years|how long|when will|when does|when is|what year|by when|"
                 r"until|ever|inevitabl\w*|someday|eventually)\b"):
            params["horizon"] = True
    elif q.player and not stat_record:
        params["player"] = q.player
    if x["limit"]:
        params["limit"] = x["limit"]
    return params


@rule("shot_value",
      words=(
       "above alley area away back bank beater beaters break buzzer chart corner cutting driving "
       "dunk dunks efficient expected fade fadeaway favorite favourite final floater floaters "
       "game hook hot jump jumper jumpers last layup layups mid midrange oop paint per place "
       "places pull pullup putback putbacks quality range restricted rim second seconds shoot "
       "shot shots spot spots step stepback three threes tip turnaround typically up usually "
       "value where winner winners winning zone zones"))
def _shot_value(q):
    """"Randle turnaround jumpers", "Curry points per shot from the corner"."""
    sv = _shot_value_params(q.text)
    if not q.one_player() or sv is None:
        return None
    params = {"player": q.player, **sv}
    if q.x["season"]:
        params["season"] = q.x["season"]
    return params


@rule("big_game",
      words=(
       "any anybody anyone be common done double doubles era eras ever game games happen "
       "happened history is leader leaders line nba night nights nowadays often other outing performance player "
       "players rare remarkable special statline times today triple unusual which would"))
def _big_game(q):
    """"how rare is a 46-point, 15-rebound game?", "who has the most 40 point
    games?", "who has the most triple-doubles this season?"."""
    x, player = q.x, q.player
    line_pairs = {stat: v for kind, stat, v in x["pairs"] if kind == "stat"}
    triple = q.has(r"\btriple doubles?\b")
    line_ok = (line_pairs or triple) and set(line_pairs) <= {"pts", "reb", "ast", "stl", "blk", "fg3m"}
    rare = q.has(r"\bhow (rare|common|often|unusual|remarkable|special)\b|\b(anyone|anybody|"
                 r"in history|all time|ever been done|other eras?|any era)\b")
    # "who has the most 40-point games", or just "most 60-point games in NBA history"
    most_players = (not player and not q.has(r"\bin (a|one) game\b")
                    and (q.has(r"\b(who|which players?)\b.*\bmost\b")
                         or not q.team and q.has(r"\b(most|leaders? in)\b.*\b(games?|nights?|triple doubles?)\b") and not q.has(r"\b(how many|teams?|franchise)\b")))
    if not line_ok:
        return None
    if most_players and (q.team or x["home_away"] or x["age"] is not None or x["through_age"] is not None or q.has(r"\b(home|road|away|losses|loss|wins?|overtime|age|by \d+)\b")):
        return None                     # league-wide counts can't be narrowed that way: better no answer than a different one
    if not ((not player and (rare or most_players or q.has(r"\bhow many (times|games|players)\b")))
            or (q.one_player() and q.has(r"\bhow (rare|common|unusual|remarkable|special)\b"))):
        return None
    params = {"line": line_pairs}
    if triple:
        # "a 40-point triple-double": 10+ in rebounds and assists too (or more, if given)
        params["line"] = {"pts": max(10, line_pairs.get("pts", 10)), "reb": max(10, line_pairs.get("reb", 10)),
                          "ast": max(10, line_pairs.get("ast", 10)),
                          **{k: v for k, v in line_pairs.items() if k not in ("pts", "reb", "ast")}}
    if player:
        params["player"] = player
    if most_players:
        params["most"] = True
        # "who has the most 30-point games?" means this season, unless it asks for all time
        if x["season"]:
            params["season"] = x["season"]
        elif x.get("since") or x.get("until"):
            params.update({k: x[k] for k in ("since", "until") if x.get(k)})
        elif not q.has(r"\b(ever|all time|alltime|career|careers|history|historically|of all time|since)\b"):
            params["season"] = CURRENT_SEASON
    return params


@rule("age",
      words=(
       "age birthday born old"))
def _age(q):
    """"how old is LeBron", "when was Wemby born"."""
    x = q.x
    if q.one_player() and q.has(r"\bhow old\b|\bborn\b|\bbirthday\b|\bage\b") \
            and not q.stats and x["age"] is None and x["through_age"] is None:
        return {"player": q.player}
    return None


@rule("player_h2h",
      words=(
       "against and each faced h2h head matchup matchups meeting meetings other played record s "
       "the to versus vs when"))
def _player_h2h(q):
    """Two players against each other: "LeBron vs Embiid head to head"."""
    if len(q.players) == 2 and q.has(r"\bhead to head\b|\bh2h\b|\bagainst each other\b|"
                                     r"\bvs each other\b|\bmatch ?ups?\b|\bfaced\b|\bmeetings?\b|\bwhen .* played\b"):
        return {"players": q.players}
    return None


@rule("compare_shots",
      words=(
       "and chart charts compare comparison court diet do does from location locations on "
       "profile profiles s selection shoot shooting shot shots the they versus vs where zone "
       "zones"))
def _compare_shots(q):
    """Before compare_players. A bare "shooting" ("Curry vs Klay shooting") or
    "where they shoot" is the shot charts side by side."""
    if len(q.players) < 2:
        return None
    if not (q.has(r"\bshot charts?\b|\bshot (zones?|locations?|selection|profiles?|diet)\b|\bwhere\b.*\bshoot")
            or (q.stats == ["fg_pct"] and q.has(r"\bshooting\b")
                and not q.has(r"\bfield goals?\b|\bfg\b|\bpercent|\bpct\b"))):
        return None
    params = {"players": q.players[:2]}
    if q.x["season"]:
        params["season"] = q.x["season"]
    return params


@rule("compare_players",
      words=(
       "compare comparison"))
def _compare_players(q):
    """Two or more players named: "Curry vs Luka points per game"."""
    if len(q.players) < 2:
        return None
    return q.filters({"players": q.players, "stats": q.stats or ["pts", "reb", "ast"]})


@rule("record_by_opponent",
      words=(
       "against all beat beaten beats best by did do does each every face favorite has have his "
       "lose loses losing losses lost matchup most opponent opponents own owns record s struggle "
       "struggles team teams the to toughest versus vs what which who win wins worst"))
def _record_by_opponent(q):
    """Record against every team: "which team does LeBron lose the most to?",
    "who has Curry beaten the most?", "LeBron record by team"."""
    if not q.one_player() or q.team:
        return None
    if not (q.has(r"\b(which|what|who)\b.*\b(team|teams|opponent)?\b.*\b(lose|loses|lost|losing|beat|beats|"
                  r"beaten|wins? against|owns?|struggles?)\b")
            or q.has(r"\b(record|losses|wins)\b.*\b(by|against|vs|versus) (each|every|all)? ?(team|teams|opponents?)\b")
            or q.has(r"\b(toughest|worst|best|favorite) (opponent|matchup|team to face)\b")):
        return None
    sort = ("wins" if q.has(r"\b(beat|beats|beaten|wins? against|owns?)\b") and not q.has(r"\blos") else
            "worst" if q.has(r"\b(toughest|worst|struggles?)\b") else
            "best" if q.has(r"\b(best|favorite)\b") else "losses")
    return {"player": q.player, "sort": sort}


@rule("record",
      words=(
       "team usually still attempted attempts did do does double doubles fires gets has have hits hoists how "
       "launches less loss losses made makes more much often pct percentage plays puts record "
       "scored scores shooting shoots shot take takes taking took triple up when win winning "
       "wins"))
def _record(q):
    """Win-loss record: "Luka's record when he scores 40+", "Curry's record vs
    the Lakers", "how much / how often do the Warriors win when Curry ...",
    "when Wemby blocks 7 shots, does his team usually win?"."""
    win_when = q.has(r"\bhow (much|often) (do|does|did)\b.*\bwin\b|\b(do|does|did)\b.*\bwin (more|less)?\s*when\b"
                     r"|\bwin(s|ning)? (percentage |pct |% )?when\b"
                     r"|\bwhen\b.*\b(does|do|did) (his|the|their) team (usually |still |ever )?win\b")
    if not q.one_player() or not (
            win_when or q.has(r"\b(record|win loss|win percentage|win pct|win %)\b|\bhow many (wins|games did \w+ win)\b")):
        return None
    params = {"player": q.player}
    conditions = q.game_conditions()
    if conditions:
        params["conditions"] = conditions
    # a team named without "vs/against" is his own team: "Warriors record when
    # Curry takes 10 threes" is Golden State's record, not games against it
    own = q.team and not q.has(r"\b(vs|versus|against|facing|face|faced|playing|play|plays|played|over|beat|"
                               r"beats|beating)\b")
    params = q.filters(params, opponent=not own)
    params.pop("result", None)   # a record already counts wins and losses
    if own:
        params["team"] = q.team
    return params


@rule("streak",
      words=(
       "consecutive double doubles longest row straight streak streaks triple"))
def _streak(q):
    """"longest streak of 30 point games", "triple doubles in a row"."""
    if q.player and q.has(r"\b(streaks?|straight|consecutive|in a row)\b"):
        conditions = q.game_conditions()
        if conditions:
            return q.filters({"player": q.player, "conditions": conditions})
    return None


@rule("recent_games",
      words=(
       "eight few fifteen five four last lately latest night nine outing past played playing "
       "previous recent recently seven six ten three twenty two"))
def _recent_games(q):
    """Recent form: "Curry's last 10 games", "how has Luka played lately"."""
    m = re.search(r"\blast (\d+|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty)\b", q.text)
    one = q.has(r"\b(last|latest|most recent|previous) (game|night|outing)\b")
    if not q.player or not (m or one or q.has(r"\b(lately|recently|recent|last few games|past few games)\b")):
        return None
    words = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
             "nine": 9, "ten": 10, "fifteen": 15, "twenty": 20}
    n = (int(m.group(1)) if m.group(1).isdigit() else words[m.group(1)]) if m else 1 if one else 5
    params = {"player": q.player, "n": n}
    if q.stats:
        params["stats"] = q.stats
    return q.filters(params)



@rule("best_games",
      words=(
       "date high highs night nights one single when"))
def _best_games(q):
    """Single-game highs: "career high", "most points in a game", "Luka's
    highest-scoring game against the Celtics"."""
    if not q.player or not q.has(SINGLE_GAME) or q.x["pairs"]:
        return None
    params = {"player": q.player, "stat": q.stats[0] if q.stats else "pts"}
    if q.has(r"\b(lowest|fewest|worst)\b"):
        params["ascending"] = True
    if q.x["limit"]:
        params["limit"] = q.x["limit"]
    return q.filters(params)


@rule("career_stat")
def _career_stat(q):
    """Career totals: "SGA career points"."""
    if not q.player or not q.has(r"\bcareer\b") or q.has(r"\bseason\b"):
        return None
    params = {"player": q.player, "stats": q.stats or ["pts", "reb", "ast"]}
    for key in ("age", "through_age"):
        if q.x[key] is not None:
            params[key] = q.x[key]
    return params


@rule("game_count",
      words=(
       "count double doubles ever number often playoff playoffs postseason times triple"))
def _game_count(q):
    """Counting games: "how many 30 point games", "how many triple doubles",
    and the short forms "SGA 40-point games", "Jokic triple doubles", "Luka games with 30+"."""
    triple_or_double = q.has(r"\btriple doubles?\b|(?<!triple )\bdouble doubles?\b")
    counting = q.has(r"\bhow many\b|\bnumber of\b|\bcount\b|\bhow often\b|\bever\b|\btimes\b")
    short_form = (q.has(r"\b(games|nights)\b|\b(triple|double)[- ]?doubles\b")
                  and not q.has(r"\b(average|averages|avg|per game|ppg|rpg|apg|percent|percentage|rate|share)\b"))
    if not q.player or not (q.x["pairs"] or triple_or_double) or not (counting or short_form):
        return None
    conditions = q.game_conditions()
    if not conditions:
        return None
    params = q.filters({"player": q.player, "conditions": conditions})
    if q.has(r"\b(playoffs?|postseason)\b"):
        params["playoffs"] = True        # "LeBron 50-point playoff games"
    return params


@rule("best_season",
      words=(
       "greatest"))
def _best_season(q):
    """Best / worst season: "Curry's best 3-point season", "in which season did
    Luka average the most assists?"."""
    if not q.player or not q.has(r"\bseasons?\b"):
        return None
    if not (q.has(r"\b(best|worst|top|highest|lowest|greatest)\b")
            or (q.stats and q.has(r"\b(which|what) (season|year)\b.*\b(most|fewest|(?<!at )least)\b"))):
        return None
    stat = q.stats[0] if q.stats else "pts"
    conditions, extra = _thresholds(q.x["pairs"], stat)
    params = {"player": q.player, "stat": stat, **extra}
    if conditions:
        params["min"] = conditions
    if q.has(r"\b(worst|lowest|fewest|(?<!at )least)\b") and stat != "tov":
        params["ascending"] = True
    return params


@rule("league_leaders",
      words=(
       "best efficient field free goal great greatest leaderboard leaderboards leading point "
       "ranked ranking rankings shooter shooters three throw throws top"))
def _best_shooters(q):
    """"best free throw shooters", "best three point shooters", "best shooters": percentages."""
    if q.player or not q.has(r"\bshooters?\b") or not q.has(r"\b(best|top|great\w*|most efficient)\b"):
        return None
    stat = ("ft_pct" if q.has(r"\bfree throw") else "fg3_pct" if q.has(r"\b(three|3)") else
            "fg_pct" if q.has(r"\bfield goal") else "ts_pct")
    params = {"stat": stat}
    if stat != "ts_pct":
        params["min"] = {"fg3a" if stat == "fg3_pct" else "fta" if stat == "ft_pct" else "fga":
                         100 if stat == "fg3_pct" else 75 if stat == "ft_pct" else 200}
    if q.team:
        params["team"] = q.team
    return params


@rule("league_leaders")
def _league_leaders(q):
    """No player named, a stat, and asks who leads / is top. "most assists in a
    game" is a single-game question, which season totals can't answer, so it's
    left unparsed rather than answered as a per-game average."""
    x = q.x
    if q.player or not q.stats or q.has(SINGLE_GAME) or not q.has(
            r"\b(who|leads?|leaders?|leading|top|most|highest|lowest|fewest|best|leaderboards?|rankings?|ranked)\b"):
        return None
    stat = q.stats[0]
    conditions, extra = _thresholds(x["pairs"], stat)
    params = {"stat": stat, **extra}
    if "min" in conditions:
        params["min_minutes"] = conditions.pop("min")
    if conditions:
        params["min"] = conditions
    if q.team:
        params["team"] = q.team
    if x["limit"]:
        params["limit"] = x["limit"]
    if x["season"]:
        params["season"] = x["season"]
    if q.has(r"\btotals?\b"):
        params["per"] = "total"
    if q.has(r"\b(lowest|fewest)\b"):
        params["ascending"] = True
    return params


@rule("player_averages",
      words=(
       "compare compared doing double last line statline triple versus"))
def _player_averages(q):
    """Last: a player's numbers, optionally vs a team, in a season, home or
    away, in wins or losses ("LeBron at age 20" or "Kawhi Leonard this season"
    with no stat named is his line then too; a bare season only when nothing
    else in the question went unread: "LeBron's salary this season" isn't a stat line)."""
    x = q.x
    if not q.player:
        return None
    if not (q.stats or q.has(r"\b(averag\w*|numbers|stats|statline|line|doing)\b")
            or (len(q.players) == 1 and (x["age"] is not None or x["through_age"] is not None))
            or (len(q.players) == 1 and x["seasons"] and not unread_words(q.question, "player_averages"))):
        return None
    params = q.filters({"player": q.player, "stats": q.stats or ["pts", "reb", "ast"]})
    if len(x["seasons"]) >= 2:
        params.pop("season", None)
        params["split"] = {"season": x["seasons"]}
    elif x["home_away"] == "split":
        params["split"] = {"home_away": ["home", "away"]}
    elif x.get("result") == "split":
        params.pop("result", None)
        params["split"] = {"result": ["W", "L"]}
    if q.has(r"\btotal\b") and not q.has(r"\bper game\b"):
        params["totals"] = True
    # the same situations a team's games can be narrowed to (engine/team_facts.py)
    f = {k: v for k, v in _team_filters(q).items() if k in ("quality", "conference", "back_to_back", "month")}
    if f and "split" not in params:
        params["filters"] = f
    return params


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


@lru_cache(maxsize=1)
def _coach_patterns():
    """One compiled pattern per coach table, longest names first, so finding
    coaches is one scan of the question instead of one regex per coach."""
    def pattern(table):
        keys = sorted(table, key=len, reverse=True)
        return re.compile(r"(?<![a-z0-9])(?:" + "|".join(map(re.escape, keys)) + r")(?![a-z0-9])") if keys else None
    full, last = _coach_names()
    return pattern(full), pattern(last)


def _coach_spans(text, keyword=True):
    """[(start, end, coach)] for coaches named in the text: full names always,
    last names only when `keyword` (the question says "coach": Kerr, Kidd and
    Rivers are players too). Full names win where they overlap."""
    full, last = _coach_names()
    full_re, last_re = _coach_patterns()
    out, covered = [], set()
    for table, rx, use in ((full, full_re, True), (last, last_re, keyword)):
        if not use or rx is None:
            continue
        for m in rx.finditer(text):
            span = set(range(m.start(), m.end()))
            if not span & covered:
                covered |= span
                out.append((m.start(), m.end(), table[m.group()]))
    return sorted(out)


def _find_coaches(text, keyword):
    """Coaches named in the text, in order."""
    return list(dict.fromkeys(n for _, _, n in _coach_spans(text, keyword)))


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


# Words each category reads (from its rules), so they aren't counted as skipped
# when that category answers.
CATEGORY_WORDS = {}
for _r in RULES:
    CATEGORY_WORDS.setdefault(_r.category, set()).update(_r.words)


def unread_words(question, category):
    """Words in the question that the chosen category didn't read.

    The rules answer confidently even when they skip a word that changes the
    question: "30+ points with zero turnovers" becomes a count of 30-point games,
    "field goal percentage in wins" becomes a career average. A non-empty list
    means the rules probably answered a nearby question instead, and
    llm_sql.ask_hybrid hands the question to the LLM.
    """
    if category in ("unknown", "ambiguous"):
        return []
    question = _date_range(question)[2]      # a date phrase is read, not skipped
    named, cleaned = _season_mentions(question)
    text = normalize(cleaned if named else question)
    _, _, text = _ages(text)   # "at 20", "by age 25": read by _extract as age filters
    # "this season", "last year": read by _extract as the season filter
    text = re.sub(r"\b(this|current|last) (season|year)\b", " ", text)
    text = re.sub(RESULT_WIN + "|" + RESULT_LOSS, " ", text)   # "in wins": the result filter
    if category == "player_averages":
        text = re.sub(SITUATIONS, " ", text)          # read by _team_filters
    _, _, covered = _find_players(text)
    if category == "coach":
        for start, end, _ in _coach_spans(text):
            covered |= set(range(start, end))
    known = STOPWORDS | FUNCTION_WORDS | CATEGORY_WORDS.get(category, set())
    if category == "league_leaders" and re.search(r"\bplayers?\b.*\bthe team\b", text):
        known = known | {"team"}            # "which Celtics player leads the team in assists"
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
    unread = unread_words(question, category)
    if category == "unknown":
        result = follow_query("unknown", question, question)
        why = next((s for p, s in CANT[:6] if re.search(p, normalize(question))), None)
        if why:                 # it's not the wording: we don't have that
            result = {**result, "answer": why}
    elif set(unread) - HARMLESS:
        # part of the question went unread, so the answer would be to a nearby
        # question. Say what's missing and offer the nearby one instead
        from engine.handlers import _log_failed
        _log_failed(category, params, question, "unread: " + " ".join(unread))      # what to learn next
        result = {"category": "partial", **_partial(question, category, [w for w in unread if w not in HARMLESS])}
    else:
        result = follow_query(category, params, question)
    return {**result, "question": question, "params": params, "unread": unread}


# skipping these never changes the answer
HARMLESS = {"database", "grabbed", "please", "exactly", "actually", "overall", "nba", "basketball", "play"}
CANT = (        # what we don't have, said plainly
    (r"\b(1st|2nd|3rd|4th|first|second|third|fourth) (quarter|half)|quarters?|halves|half\b", "We don't have stats by quarter or half yet."),
    (r"\bbench|starters?|starting\b", "We don't have who started and who came off the bench."),
    (r"\bpaint\b", "We don't have points in the paint."),
    (r"\bsalar\w+|paid|contracts?|money\b", "We don't have salaries or contracts."),
    (r"\btall\w*|height|weigh\w*\b", "We don't have heights or weights."),
    (r"\brookies?\b", "We can't narrow that to rookies yet."),
    (r"\bplayoffs?|postseason|finals\b", "We can't answer that for the playoffs yet, only the regular season."),
)


def _partial(question, category, missed):
    """An honest answer when part of a question can't be read: what's missing,
    and the question without it if that one works."""
    text = normalize(question)
    said = next((s for p, s in CANT if any(re.search(p, w) for w in missed) and re.search(p, text)), None)
    if not said:
        words = " ".join(missed)
        said = f"We can't answer the \u201c{words}\u201d part of that yet."
    # the same question without the words we can't use, if it still reads as this kind
    drop = "|".join(re.escape(w) for w in missed)
    # (only a phrase that lifts out whole, "in the 4th quarter": otherwise what's left isn't a sentence)
    rest, cut = re.subn(rf"\s*\b(?:in|on|at|off|vs|versus|against|since|with|without|during) (?:(?:the|a|an|his|their) )?(?:(?:{drop})\b\s*)+", " ", question, count=1, flags=re.I)
    rest = re.sub(r"\s+([?.!])", r"\1", re.sub(r"\s+", " ", rest)).strip()
    got = parse(rest)[0] if cut else "unknown"
    nearby = rest if got == category and not unread_words(rest, got) else None
    return {"answer": said, "analysis": "", "table": None, "data": {"nearby": nearby}}
