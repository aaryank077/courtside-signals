"""Headlines -> stat questions the engine can answer.

Three stages, so every question shown is answerable and the question types
stay an editorial choice rather than whatever a model writes:

1. Frame: read a headline (and its first sentence) into a typed frame: what
   kind of story it is, the players, the main player's stat line, the shot
   (for game-winners) and any team streak. A model does this when one is
   available (Claude by default, or a local Ollama model), constrained to
   FRAME_SCHEMA; otherwise rules do it. Frames are cached by URL, so each
   headline costs at most one model call.
2. Templates: each kind maps to question templates (QUESTIONS_BY_KIND).
   Big games ask how rare the line is; game-winners ask what the shot is
   usually worth. Kinds with no stat angle (off-court news, highlight
   videos) produce nothing.
3. Gate: a question is kept only if the parser reads it as the category its
   template intends, with no skipped words.
"""

import json
import re

from engine.parser import news_players, normalize, parse, unread_words
from engine.vocab import TEAMS

KINDS = ["big_game", "season_high", "game_winner", "debut", "injury_out",
         "injury_return", "team_streak", "preview", "feature", "fantasy",
         "off_court", "highlights", "other"]
LINE_STATS = ["pts", "reb", "ast", "stl", "blk", "fg3m"]
STAT_NOUN = {"pts": "point", "reb": "rebound", "ast": "assist", "stl": "steal",
             "blk": "block", "fg3m": "three"}

FRAME_SCHEMA = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": KINDS},
        "main_player": {"type": "string"},
        "players": {"type": "array", "items": {"type": "string"}},
        "teams": {"type": "array", "items": {"type": "string"}},
        "stat_line": {
            "type": "object",
            "properties": {s: {"type": "integer"} for s in LINE_STATS},
            "required": LINE_STATS, "additionalProperties": False,
        },
        "shot": {
            "type": "object",
            "properties": {"action": {"type": "string"}, "late": {"type": "boolean"}},
            "required": ["action", "late"], "additionalProperties": False,
        },
        "streak": {
            "type": "object",
            "properties": {"team": {"type": "string"}, "length": {"type": "integer"},
                           "winning": {"type": "boolean"}},
            "required": ["team", "length", "winning"], "additionalProperties": False,
        },
    },
    "required": ["kind", "main_player", "players", "teams", "stat_line", "shot", "streak"],
    "additionalProperties": False,
}

FRAME_PROMPT = """\
You read NBA news headlines and fill in a frame describing the story. Return
only the JSON frame.

kind, one of:
- big_game: a player's standout box score in a game (e.g. 35 points, 11 assists)
- season_high: a season-high or career-high game
- game_winner: a game-winning or buzzer-beating shot
- debut: a player's first game for a team or in the league
- injury_out: a player out, missing games or injured
- injury_return: a player returning or about to return from injury
- team_streak: a team's winning or losing streak
- preview: a preview of an upcoming game
- feature: rankings, analysis, insider notes
- fantasy: fantasy basketball or betting advice
- off_court: business, media, coaches, life off the court
- highlights: a highlight video with no story
- other: anything else

Fields:
- main_player: the full name of the player the story is about, or "".
  Players only: never coaches, executives or broadcasters.
- players: every NBA player named, full names.
- teams: three-letter abbreviations of the teams involved (LAL, BOS, ...).
- stat_line: the main player's numbers from this game; 0 for any not stated.
  fg3m is three-pointers made.
- shot: for game-winners, the shot type in a few words (e.g. "turnaround
  jumper", "step-back three", "layup") and late=true; otherwise "" and false.
- streak: for team streaks, the team abbreviation, the streak length so far
  (count this game if it extended it) and winning=true/false; otherwise "",
  0, false.
"""

FRAME_EXAMPLES = [
    ("Cooper Flagg has 35 points, 11 assists and 7 rebounds as the Mavericks beat the Bucks 119-104",
     {"kind": "big_game", "main_player": "Cooper Flagg", "players": ["Cooper Flagg"],
      "teams": ["DAL", "MIL"], "stat_line": {"pts": 35, "reb": 7, "ast": 11, "stl": 0, "blk": 0,
                                            "fg3m": 0},
      "shot": {"action": "", "late": False}, "streak": {"team": "", "length": 0, "winning": False}}),
    ("Julius Randle's turnaround jumper at the buzzer gives Nets a 108-106 win over Pistons",
     {"kind": "game_winner", "main_player": "Julius Randle", "players": ["Julius Randle"],
      "teams": ["BKN", "DET"], "stat_line": {s: 0 for s in LINE_STATS},
      "shot": {"action": "turnaround jumper", "late": True},
      "streak": {"team": "", "length": 0, "winning": False}}),
    ("Rockets coach Ime Udoka ejected after yelling at officials",
     {"kind": "off_court", "main_player": "", "players": [], "teams": ["HOU"],
      "stat_line": {s: 0 for s in LINE_STATS}, "shot": {"action": "", "late": False},
      "streak": {"team": "", "length": 0, "winning": False}}),
]


def empty_frame(kind="other"):
    return {"kind": kind, "main_player": "", "players": [], "teams": [],
            "stat_line": {s: 0 for s in LINE_STATS}, "shot": {"action": "", "late": False},
            "streak": {"team": "", "length": 0, "winning": False}}


# ---------------------------------------------------------------- frame: model

def frame_with_model(title, body="", client=None, model=None):
    """Frame from a model (Claude by default; "ollama/<name>" for a local one),
    or None if the call fails or the model declines."""
    from engine import llm_sql
    model = model or llm_sql.MODEL
    if client is None and not model.startswith(llm_sql.LOCAL_PREFIX):
        client = llm_sql._default_client()
    messages = []
    for headline, frame in FRAME_EXAMPLES:
        messages += [{"role": "user", "content": headline},
                     {"role": "assistant", "content": json.dumps(frame)}]
    messages.append({"role": "user", "content": f"{title}\n{body}".strip()})
    try:
        out, _ = llm_sql._call(client, model, FRAME_PROMPT, messages, schema=FRAME_SCHEMA)
    except Exception:
        return None
    if out.get("_refused") or out.get("_bad_json") or out.get("kind") not in KINDS:
        return None
    return out


# ---------------------------------------------------------------- frame: rules

NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen".split())}
for _t, _tens in enumerate("twenty thirty forty fifty sixty seventy".split(), start=2):
    NUMBER_WORDS[_tens] = _t * 10
    for _u, _unit in enumerate("one two three four five six seven eight nine".split(), start=1):
        NUMBER_WORDS[f"{_tens}-{_unit}"] = _t * 10 + _u
STAT_PATTERNS = {"pts": r"points?", "reb": r"rebounds?|boards", "ast": r"assists?",
                 "stl": r"steals?", "blk": r"blocks?|blocked shots",
                 "fg3m": r"3-pointers?|three-pointers?|threes"}


# single-game records: a number above one is a team's, or a misreading
# ("Hornets hit 23 3-pointers" isn't anyone's 23 threes)
SINGLE_GAME_RECORD = {"pts": 100, "reb": 55, "ast": 30, "stl": 11, "blk": 17, "fg3m": 14}


def plausible(line):
    """The line with any stat above its single-game record dropped."""
    return {s: (v if v <= SINGLE_GAME_RECORD.get(s, 999) else 0) for s, v in line.items()}


def _number(token):
    return int(token) if token.isdigit() else NUMBER_WORDS.get(token.lower())


def stat_line(text):
    """The first number given for each stat: '35 points, 11 assists and seven rebounds'.
    "19 of his 39 points" counts as 39: the game total, not the quarter."""
    line = {s: 0 for s in LINE_STATS}
    words = "|".join(sorted(NUMBER_WORDS, key=len, reverse=True))
    num = rf"(\d+|{words})"
    for stat, noun in STAT_PATTERNS.items():
        m = (re.search(rf"(?<![\w-]){num}\s+of\s+(?:his|her|their)\s+{num}\s+(?:{noun})\b", text, re.I))
        token = m.group(2) if m else None
        if token is None:
            m = re.search(rf"(?<![\w-]){num}\s+(?:{noun})\b", text, re.I)
            token = m.group(1) if m else None
        if token is not None and _number(token) is not None:
            line[stat] = _number(token)
    return line


def _first_sentence(body):
    """The lede: ESPN recaps open with the main player's line ("— X scored 25
    points and had a career-high 14 rebounds, and ...")."""
    body = re.sub(r"^[\s—–-]+", "", body or "")
    m = re.search(r"(?<!\b[A-Z])(?<!\bvs)(?<!\bJr)(?<!\bSr)[.!?](\s|$)", body)
    return body[:m.start() + 1] if m else body


def _players(text):
    """Players named, dropping anyone introduced as a coach."""
    norm = normalize(text)
    names = news_players(norm)
    coached = {n for n in names
               if re.search(rf"\bcoach(es)? {re.escape(normalize(n))}\b", norm)}
    return [n for n in names if n not in coached]


def _own_milestone(title, player):
    """True when the headline's return or debut is the main player's own ("scores
    29 in return", "28 points in his debut"), not someone else's ("spoil AJ
    Dybantsa's return"), so the return/debut rules should decide the kind."""
    low = title.lower()
    if not re.search(r"\b(return|returns|returning|debut)\b", low):
        return False
    other = re.search(r"\b([a-z.\-]+)['’]s (?:\w+ )?(?:return|debut)\b", low)
    return not (other and other.group(1) not in normalize(player).split())


# "return to New York" is a road trip; "return to action", "return Friday" is a comeback
RETURNS = re.compile(r"\bback from\b|\b(?:return|returns|returning)\b(?! to (?!action|play|the (?:court|floor|lineup|team)|"
                     r"court|practice|lineup|form|game))")
OFF_COURT = re.compile(r"\b(nike|adidas|sneakers?|shoes?|lawsuits?|sues?|sued|suing|endorsements?|documentary|podcast|"
                       r"ownership|stake in|arrest\w*|charity)\b")
# a new team: players are only named in passing ("... expansion to Las Vegas: Seattle, LeBron James")
EXPANSION = re.compile(r"\bexpansion\b|\b(?:las )?vegas\b.*\b(?:franchises?|ownership|owners?)\b|"
                       r"\b(?:franchises?|ownership|owners?)\b.*\b(?:las )?vegas\b", re.I)


GUIDE = re.compile(r"\b(where|how) to watch\b|\blive (updates|blog|stream)\b|\binjury (news|reports?|updates?)\b|\b(tv channel|start time|what channel|tipoff time)\b")


def _named_absent(title, player):
    """"without Luka Doncic", "the Zion Williamson-less Pelicans"."""
    if not player:
        return False
    t, last = normalize(title), re.escape(normalize(player).split()[-1])
    return bool(re.search(rf"\bwithout (?:\w+ )?{last}\b|\b{last} ?less\b", t))


def frame_with_rules(title, body=""):
    text = f"{title}. {body}"
    low = text.lower()
    if title.strip().endswith("Game Highlights"):
        return empty_frame("highlights")
    frame = empty_frame()
    tlow = title.lower()
    # roundups (power rankings, takeaways, grades) name players in passing in the
    # summary; only a player in the headline itself is what the story is about
    roundup = re.search(r"\b(power rankings?|rankings|takeaways|winners and losers|mailbag|"
                        r"grades|mock draft|predictions|overreactions|observations)\b", tlow)
    frame["players"] = _players(title) or ([] if roundup else _players(body))
    frame["main_player"] = frame["players"][0] if frame["players"] else ""
    frame["teams"] = [abbr for abbr, words in TEAMS.items()
                      if any(re.search(rf"\b{re.escape(w)}\b", low) for w in words)][:2]
    # the headline's numbers, topped up from the lede ("15 of Spurs' last 16 points"
    # in the title, "19 of his 39 points" in the body): the larger of each
    # a headline that names no player ("Hornets hit 23 3-pointers to beat
    # Thunder") gives the team's numbers: they're nobody's stat line, and the
    # lede's player line isn't what the story is about
    title_players = _players(title)
    head = stat_line(title) if title_players else {s: 0 for s in LINE_STATS}
    lede = stat_line(_first_sentence(body)) if title_players or not frame["players"] else {s: 0 for s in LINE_STATS}
    line = plausible({s: max(head[s], lede[s]) for s in LINE_STATS})
    has_line = line["pts"] >= 20 or line["reb"] >= 12 or line["ast"] >= 10 or line["blk"] >= 5
    frame["career_high"] = [s for s in LINE_STATS if line[s] and re.search(
        rf"career[- ]high (?:{line[s]} )?(?:{STAT_PATTERNS[s]})|career[- ]high[^.]{{0,20}}{line[s]} (?:{STAT_PATTERNS[s]})",
        low)]

    if GUIDE.search(tlow) and not has_line:
        # "Spurs vs. Knicks live updates, injury news, where to watch": about the
        # game. "Injury" there doesn't mean the player its summary names is out
        frame.update(kind="preview", players=title_players, main_player=title_players[0] if title_players else "")
    elif OFF_COURT.search(tlow) and not has_line:
        frame["kind"] = "off_court"        # a shoe deal or a lawsuit has no stat angle
    elif roundup:
        frame["kind"] = "feature"
    elif re.search(r"\b(buzzer|game-winn|game winn|as time expired|at the horn)", low):
        frame["kind"] = "game_winner"
        from engine.shots import ACTIONS
        action = next((w for w in sorted(ACTIONS, key=len, reverse=True)
                       if re.search(rf"\b{w}\b", normalize(title))), "")
        frame["shot"] = {"action": action, "late": True}
    elif re.search(r"\b(fantasy|bets?|betting)\b", low):
        frame["kind"] = "fantasy"
    elif has_line and frame["main_player"] and not _own_milestone(title, frame["main_player"]) and re.search(
            r"\b(season-high|career-high|best game of the season)\b", low):
        frame["kind"] = "season_high"
    elif has_line and frame["main_player"] and not _own_milestone(title, frame["main_player"]) and re.search(
            r"\b(scores?|scored|had|has|records?|posts?)\b", low):
        frame["kind"] = "big_game"     # "X scores 25 ... spoil Y's return" is X's game
    elif re.search(r"\bdebut\b", low):
        frame["kind"] = "debut"
    elif re.search(r"\b(not|won't|won’t|without) (return|returning|play|playing)\b", tlow) or _named_absent(
            title, frame["main_player"]):
        frame["kind"] = "injury_out"
    elif re.search(r"\b(plays?|played|playing) through\b", tlow):
        frame["kind"] = "injury_return"    # hurt, but on the floor
    elif RETURNS.search(tlow):
        frame["kind"] = "injury_return"
    elif re.search(r"\b(out (?:with|vs|against|indefinitely|until)|sidelined|sits out|out at least|to miss|will miss|out for|sprain|strain|injur|"
                   r"contusion|ruled out|\(\w+\) to miss|blood clot|fitness to play|surgery)", tlow):
        frame["kind"] = "injury_out"
    elif re.search(r"\b(season-high|career-high|best game of the season)\b", low) and has_line:
        frame["kind"] = "season_high"
    elif re.search(r"\b(straight win|win streak|winning streak|losing streak|skid|"
                   r"\d+(st|nd|rd|th) straight)\b", low) and not has_line:
        frame["kind"] = "team_streak"
        m = re.search(r"\b(\d+)(?:st|nd|rd|th)? (?:straight|-game)", low)
        frame["streak"] = {"team": frame["teams"][0] if frame["teams"] else "",
                           "length": int(m.group(1)) if m else 0,
                           "winning": not re.search(r"skid|losing", low)}
    elif has_line and frame["main_player"]:
        frame["kind"] = "big_game"
    elif re.search(r"\(\d+-\d+, \w+ in the (eastern|western) conference\)", low):
        frame["kind"] = "preview"
    elif re.search(r"\b(rankings?|buzz|risers|fallers|how an?|why|trade talks?|untouchable|"
                   r"athlete of the year|mvp|award)\b", low):
        frame["kind"] = "feature"
    elif not frame["players"]:
        frame["kind"] = "off_court" if re.search(r"\b(coach|network|contract|sources)\b", low) \
            else "other"
    if frame["kind"] == "injury_out" and not title_players:
        frame.update(kind="other", players=[], main_player="")      # it names nobody, and the summary may only mention him
    if frame["kind"] in ("big_game", "season_high"):
        frame["stat_line"] = line
    frame["legend"] = _legend(title, _players(title))
    frame["title"] = title
    return frame


# ---------------------------------------------------------------- templates

def _line_phrase(line, limit=3):
    """'46-point, 15-rebound' from the biggest parts of a stat line."""
    parts = [(s, v) for s, v in line.items() if v and s in LINE_STATS][:limit]
    return ", ".join(f"{v}-{STAT_NOUN[s]}" for s, v in parts)


def _shot_phrase(action):
    from engine.shots import ACTIONS
    norm = normalize(action or "")
    word = next((w for w in sorted(ACTIONS, key=len, reverse=True)
                 if re.search(rf"\b{w}\b", norm)), None)
    if not word:
        return None
    plural = {"jumper": "jumpers", "dunk": "dunks", "layup": "layups", "floater": "floaters",
              "hook": "hook shots", "turnaround": "turnaround jumpers",
              "fadeaway": "fadeaways", "step back": "step back jumpers",
              "pull up": "pull up jumpers"}
    return plural.get(word, word)


def _team_word(abbr):
    words = TEAMS.get(abbr) or []
    single = [w for w in words if " " not in w and len(w) > 3]
    word = (single or words or [None])[0]
    return " ".join(w[:1].upper() + w[1:] for w in word.split()) if word else None     # "76ers", not "76Ers"


def notable(line):
    """Worth a "how rare is this?" question: a 35-point game, 20 rebounds,
    15 assists, 7 blocks, 6 steals, 8 threes, or 30 points with 10+ of
    rebounds or assists."""
    return (line["pts"] >= 35 or line["reb"] >= 20 or line["ast"] >= 15
            or line["blk"] >= 7 or line["stl"] >= 6 or line["fg3m"] >= 8
            or (line["pts"] >= 30 and (line["reb"] >= 10 or line["ast"] >= 10)))


STAT_PLURAL = {"pts": "points", "reb": "rebounds", "ast": "assists", "stl": "steals",
               "blk": "blocks", "fg3m": "threes"}


def _big_game_questions(frame):
    """Questions with the story's angle first: how rare the line is, the career
    high the story mentions, then how often this player does it."""
    line = {s: frame["stat_line"].get(s, 0) for s in LINE_STATS}
    player, out = frame["main_player"], []
    if notable(line):
        out.append((f"How rare is a {_line_phrase(line)} game?", "big_game"))
    for stat in frame.get("career_high") or []:
        if player:
            out.append((f"{player} career high in {STAT_PLURAL[stat]}", "best_games"))
    if line["pts"] >= 40:
        out.append((f"Who has the most {line['pts']}-point games this season?", "big_game"))
    if player and line["pts"] >= 30:
        # a routine night for a star: how often this season, not a career count in the hundreds
        out.append((f"How many {line['pts']}-point games does {player} have"
                    + ("?" if notable(line) else " this season?"), "game_count"))
    if player and not frame.get("career_high"):
        out.append((f"{player} career high in points", "best_games"))
    return out


def _game_winner_questions(frame):
    player, out = frame["main_player"], []
    if not player:
        return out
    shot = _shot_phrase(frame["shot"]["action"])
    if shot:
        out.append((f"How many points per shot does {player} score on {shot}?", "shot_value"))
    out.append((f"{player} points per shot at the buzzer", "shot_value"))
    out.append((f"Where does {player} score best?", "shot_value"))
    return out


def absence(player):
    """(team, games missed, straight games out now) this season, or None."""
    import sqlite3
    from engine import roster
    from engine.handlers import DB_PATH
    from engine.vocab import CURRENT_SEASON
    pid = next((i for i, n in roster.current_season().items() if n == player), None)
    if pid is None:
        return None
    try:
        conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
        try:
            mine = conn.execute("SELECT game_id, substr(matchup, 1, 3) FROM games WHERE player_id = ? AND season_id = ?",
                                (pid, f"2{CURRENT_SEASON[:4]}")).fetchall()
            if not mine:
                return None
            played = {g for g, _ in mine}
            # the team of his latest game, and its games since he joined
            days = conn.execute("SELECT game_date, game_id, team FROM team_games WHERE season = ? ORDER BY game_date",
                                (CURRENT_SEASON,)).fetchall()
        finally:
            conn.close()
    except sqlite3.Error:
        return None
    teams = dict(mine)
    his = [(d, g) for d, g, t in days if teams.get(g) == t]
    if not his:
        return None
    team = teams[his[-1][1]]
    since = min(d for d, g in his if teams[g] == team)
    sched = [g for d, g, t in days if t == team and d >= since]
    out_now = 0
    for g in reversed(sched):
        if g in played:
            break
        out_now += 1
    return team, sum(g not in played for g in sched), out_now


def without_question(player):
    """"Lakers without Luka Dončić", or None if he hasn't missed a game."""
    got = absence(player)
    return f"{_team_word(got[0])} without {player}" if got and got[1] and _team_word(got[0]) else None


def _injury_questions(frame, returning=False):
    """A player out: how his team does without him, then his injury history.
    One who's back: how he's played, then the history. Whether he's out now is
    read from the games ("aiming to return in January" is still out)."""
    p = frame["main_player"]
    if not p:
        return []
    got = absence(p)
    history = (f"{p} injury history", "availability")
    if returning and not (got and got[2] >= 2):
        return [(f"{p} last 5 games", "recent_games"), history]
    team = without_question(p)
    if team:
        return [(team, "without"), history]
    # nothing to show without him yet: his history, then what they'll miss
    return [history, (f"{p} usage and turnovers", "usage")]


QUESTIONS_BY_KIND = {
    "big_game": _big_game_questions,
    "season_high": _big_game_questions,
    "game_winner": _game_winner_questions,
    "debut": lambda f: [(f"{f['main_player']} career stats", "career_stat")] if f["main_player"] else [],
    "injury_out": lambda f: _injury_questions(f),
    "injury_return": lambda f: _injury_questions(f, returning=True),
    # a team on a run: what it's good at, then who's scoring
    "team_streak": lambda f: [q for q in [
        (f"What are the {_team_word(f['streak']['team'] or (f['teams'] or [''])[0])} good at?", "team_profile"),
        (f"Which {_team_word(f['streak']['team'] or (f['teams'] or [''])[0])} player leads in points?", "league_leaders")]]
                             if _team_word(f["streak"]["team"] or (f["teams"] or [""])[0]) else [],
    "preview": lambda f: ([(f"{f['main_player']} last 5 games", "recent_games")] if f["main_player"] else
                          [(f"{_team_word(f['teams'][0])} vs {_team_word(f['teams'][1])}", "team_matchup"), (f"Are the {_team_word(f['teams'][0])} real contenders?", "power_rankings")]
                          if len(f["teams"]) == 2 else []),
    "feature": lambda f: _feature_questions(f),
    "fantasy": lambda f: [(f"{p} last 10 games", "recent_games") for p in f["players"][:2]],
}


# what a feature story is about, from its headline: the question that answers it
FEATURE_ANGLES = [
    (r"\b(danger\w*|burden|load|heliocentric|usage|carry\w*|ball[- ]dominan\w*|exhaust\w*|tired|"
     r"turnovers?|sustainab\w*|wear)\b", "{p} usage and turnovers", "usage"),
    (r"\b(injur\w*|health\w*|durab\w*|availability|load management|missed time|fragile)\b",
     "{p} injury history", "availability"),
    (r"\b(shoot\w*|threes?|3-point\w*|jumper|range|efficien\w*)\b", "{p} shooting this season", "shooting"),
]


def _feature_questions(frame):
    """A feature's angle decides the first question ("dominance is historic --
    but dangerous": usage and turnovers); then each player's season."""
    out = []
    title = (frame.get("title") or "").lower()
    p = frame["main_player"]
    if p:
        for pattern, template, category in FEATURE_ANGLES:
            if re.search(pattern, title):
                out.append((template.format(p=p), category))
                break
    out += [(f"{q} stats this season", "player_averages") for q in frame["players"][:2]]
    return out


LEGEND_WORDS = (r"\b(territory|joins|joined|like|company|since|echoes|shades of|reminiscent|"
                r"compared?|comparisons?|passes|passed|ties|tied|surpass(es|ed)?|record|"
                r"only (other )?player|next)\b")


def _career_years(name):
    """(first, last) season start years from player_bio, or None."""
    import sqlite3
    from engine.handlers import DB_PATH
    from engine.roster import get_players
    ids = [p["id"] for p in get_players() if p["full_name"] == name]
    if not ids:
        return None
    try:
        conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
        try:
            row = conn.execute("SELECT from_year, to_year FROM player_bio WHERE player_id = ?",
                               (ids[0],)).fetchone()
        finally:
            conn.close()
    except sqlite3.Error:
        return None
    return tuple(row) if row and row[0] and row[1] else None


def _legend(title, players):
    """The retired player a headline measures a current one against ("Wembanyama
    is nearing Wilt territory"), or "". Only someone whose career ended before
    the current player's began: two players of the same era (Draymond and Jimmy
    Butler) are rivals or teammates, not a then-and-now comparison."""
    if len(players) < 2 or not re.search(LEGEND_WORDS, title.lower()):
        return ""
    main = _career_years(players[0])
    if not main:
        return ""
    for p in players[1:]:
        other = _career_years(p)
        if other and other[1] < main[0]:
            return p
    return ""


def _legend_questions(frame):
    """A current player and a legend from the headline: the two at the same age."""
    legend, main = frame.get("legend"), frame["main_player"]
    if not legend or not main or frame["kind"] in ("off_court", "highlights"):
        return []
    return [(f"{main} vs {legend} at the same age", "compare_at_age")]


def questions(frame):
    """[(question, category)] for a frame, keeping only those the parser reads
    as intended with no skipped words."""
    out = []
    if EXPANSION.search(frame.get("title") or ""):
        wanted = [("How do expansion teams do in their first season?", "expansion")]
    else:
        wanted = _legend_questions(frame) + QUESTIONS_BY_KIND.get(frame["kind"], lambda f: [])(frame)
    for question, category in wanted:
        got, _ = parse(question)
        if got == category and not unread_words(question, got):
            out.append((question, category))
    return out


# ---------------------------------------------------------------- cache

def frame_for(post, conn=None, use_model=None, client=None):
    """Frame for a post ({title, body, url}), cached by URL in courtside.db."""
    from engine.llm_sql import llm_available
    use_model = llm_available() if use_model is None else use_model
    key = post.get("url") or post["title"]
    if conn is not None:
        import sqlite3
        try:
            conn.execute("CREATE TABLE IF NOT EXISTS headline_frames "
                         "(key TEXT PRIMARY KEY, title TEXT, source TEXT, frame TEXT)")
        except sqlite3.OperationalError:
            pass
        row = conn.execute("SELECT frame, source FROM headline_frames WHERE key = ?",
                           (key,)).fetchone()
        # model frames cost a call, so they're kept; rules frames are cheap and
        # rebuilt, so better name matching (new rookies) reaches old headlines
        if row and row[1] == "model":
            cached = json.loads(row[0])
            cached.setdefault("title", post["title"])
            return cached
    frame, source = None, "rules"
    if use_model:
        frame = frame_with_model(post["title"], post.get("body", ""), client=client)
        source = "model" if frame else "rules"
    frame = frame or frame_with_rules(post["title"], post.get("body", ""))
    frame.setdefault("title", post["title"])     # a feature's angle is read from it
    blob = json.dumps(frame)
    if conn is not None and not (row and row[0] == blob and row[1] == source):
        # a cache, so a busy database (another server writing) never costs the headlines
        import sqlite3
        try:
            conn.execute("INSERT OR REPLACE INTO headline_frames VALUES (?, ?, ?, ?)",
                         (key, post["title"], source, blob))
            conn.commit()
        except sqlite3.OperationalError:
            conn.rollback()
    return frame
