"""Every player's shot locations, from ESPN's play-by-play.

NBA.com's shot charts come one player and season at a time, and not at all to
a cloud server. ESPN's game files, which the daily update already reads, list
every shot with where it was taken, to the nearest foot, since 2002-03. Checked
against NBA.com's charts for the same shots, the two put 98% in the same zone.

    update(conn)              # this season's new games (daily)
    backfill(conn, minutes)   # past seasons, newest first, picking up where it stopped

Tables:
    shot_charts  (player_id, season, n, body): one compressed row per player-season
    shot_events  (season, event): games read, so none is read twice
    shot_seasons (season): finished seasons that are complete

engine/shots.py reads these wherever it has no NBA.com chart.
"""

import concurrent.futures as cf
import time
import zlib

import numpy as np
import pandas as pd

from engine import boxscores as B
from engine.discipline import _key
from engine.fetch import _say, no_network, with_retries
from engine.vocab import CURRENT_SEASON

FIRST_YEAR = 2002
WORKERS = 3             # games read at once: gentle on ESPN
BATCH = 60              # games per save, so a stopped run loses little
CREATE = ("CREATE TABLE IF NOT EXISTS shot_charts (player_id INTEGER, season TEXT, n INTEGER, body BLOB, "
          "PRIMARY KEY (player_id, season))",
          "CREATE TABLE IF NOT EXISTS shot_events (season TEXT, event INTEGER, PRIMARY KEY (season, event))",
          "CREATE TABLE IF NOT EXISTS shot_seasons (season TEXT PRIMARY KEY)")
SHOT = np.dtype([("event", "<u4"), ("x", "<i2"), ("y", "<i2"), ("action", "u1"), ("period", "u1"),
                 ("left", "<u2"), ("made", "u1"), ("three", "u1")])
# ESPN's names for a shot -> NBA.com's words, which questions are matched against
WORDS = (("Fade Away", "Fadeaway"), ("Pull-Up", "Pullup"))
ACTIONS = ["Jump Shot", "Pullup Jump Shot", "Driving Layup Shot", "Driving Floating Jump Shot", "Step Back Jump Shot",
           "Running Layup Shot", "Running Jump Shot", "Fadeaway Jump Shot", "Tip Shot", "Driving Finger Roll Layup",
           "Cutting Layup Shot", "Turnaround Fadeaway Jump Shot", "Layup Shot Putback", "Running Pullup Jump Shot",
           "Turnaround Jump Shot", "Driving Floating Bank Jump Shot", "Layup Shot", "Floating Jump Shot",
           "Alley Oop Dunk Shot", "Cutting Dunk Shot", "Layup Driving Reverse", "Driving Dunk Shot", "Running Dunk Shot",
           "Turnaround Hook Shot", "Driving Hook Shot", "Dunk Shot", "Running Finger Roll Layup", "Alley Oop Layup Shot",
           "Hook Shot", "Reverse Layup Shot", "Running Alley Oop Dunk Shot", "Heave Jump Shot", "Tip Dunk Shot",
           "Cutting Finger Roll Layup Shot", "Jump Shot Bank", "Pullup Bank Jump Shot", "Driving Jump Shot Bank",
           "Putback Dunk Shot", "Layup Running Reverse", "Running Alley Oop Layup Shot", "Finger Roll Layup Shot",
           "Turnaround Bank Jump Shot", "Fadeaway Bank Jump Shot", "Running Hook Shot", "Hook Bank Shot",
           "Turnaround Bank Hook Shot", "Driving Bank Hook Shot", "Step Back Bank Jump Shot", "Slam Dunk Shot",
           "Driving Slam Dunk Shot", "Reverse Dunk Shot", "Driving Reverse Dunk Shot", "Running Reverse Dunk Shot",
           "Reverse Slam Dunk Shot", "Follow Up Dunk Shot", "Other"]       # only ever add before nothing: stored by position
_ACTION = {a: i for i, a in enumerate(ACTIONS)}


def label(year):
    return f"{year}-{str(year + 1)[-2:]}"


def _ensure(conn):
    for sql in CREATE:
        conn.execute(sql)


# ---------------------------------------------------------------- one game

def _action(text):
    for ours, theirs in WORDS:
        text = text.replace(ours, theirs)
    if text in _ACTION:
        return _ACTION[text]
    # an unusual one: the plainest shot of its kind
    for word, plain in (("Dunk", "Dunk Shot"), ("Hook", "Hook Shot"), ("Layup", "Layup Shot"), ("Tip", "Tip Shot"),
                        ("Fadeaway", "Fadeaway Jump Shot"), ("Jump", "Jump Shot")):
        if word in text:
            return _ACTION[plain]
    return _ACTION["Other"]


def parse(payload, event):
    """One game file -> ([(ESPN player id, shot), ...], {ESPN id: (name, team)})."""
    names = {}
    for block in payload.get("boxscore", {}).get("players", []):
        for a in block["statistics"][0]["athletes"] if block.get("statistics") else []:
            names[a["athlete"]["id"]] = (a["athlete"].get("displayName", ""), B._code(block["team"]))
    out = []
    for p in payload.get("plays") or []:
        text, at = p.get("type", {}).get("text", ""), p.get("coordinate") or {}
        who = (p.get("participants") or [{}])[0].get("athlete", {}).get("id")
        if not p.get("shootingPlay") or "Free Throw" in text or not who or not 0 <= at.get("x", -1) <= 50 \
                or not -6 <= at.get("y", -99) <= 90:
            continue
        if "Heave" in text and not p.get("scoringPlay"):
            continue            # a missed heave at the buzzer isn't charged to the player
        clock = p.get("clock", {}).get("displayValue", "0:00")
        m, _, s = clock.rpartition(":")
        left = int(float(m or 0) * 60 + float(s or 0))
        three = p.get("pointsAttempted") == 3 or p.get("scoreValue") == 3 or "three point" in p.get("text", "").lower()
        # ESPN: feet from the left sideline and from the rim. Ours: tenths of a foot from the rim
        out.append((who, (event, round(at["x"] * 10 - 250), round(at["y"] * 10 - 2.5), _action(text),
                          min(p.get("period", {}).get("number", 1), 9), left, int(bool(p.get("scoringPlay"))), int(three))))
    return out, names


# ---------------------------------------------------------------- storing

def _decode(body):
    return np.frombuffer(zlib.decompress(body), dtype=SHOT)


def _players(conn, season):
    """(name, team) -> player id for everyone who played that season; a name
    alone too, when only one player had it."""
    both, alone = {}, {}
    for pid, name, team in conn.execute("SELECT DISTINCT player_id, player_name, substr(matchup, 1, 3) FROM games "
                                        "WHERE season_id = ?", (f"2{season[:4]}",)):
        both[_key(name), team] = pid
        alone.setdefault(_key(name), set()).add(pid)
    return both, {k: next(iter(v)) for k, v in alone.items() if len(v) == 1}


def _save(conn, season, games, both, alone, names):
    """Add these games' shots to each player's row."""
    mine = {}
    for event, shots, _ in games:
        for who, shot in shots:
            name, team = names.get(who, ("", ""))
            pid = both.get((_key(name), team)) or alone.get(_key(name))
            if pid is not None:
                mine.setdefault(pid, []).append(shot)
    events = [g[0] for g in games]
    for pid, shots in mine.items():
        new = np.array(shots, dtype=SHOT)
        row = conn.execute("SELECT body FROM shot_charts WHERE player_id = ? AND season = ?", (pid, season)).fetchone()
        if row:
            old = _decode(row[0])
            new = np.concatenate([old[~np.isin(old["event"], events)], new])
        conn.execute("INSERT OR REPLACE INTO shot_charts VALUES (?, ?, ?, ?)",
                     (pid, season, len(new), zlib.compress(new.tobytes(), 9)))
    conn.executemany("INSERT OR IGNORE INTO shot_events VALUES (?, ?)", [(season, e) for e in events])
    conn.commit()


def _months(year):
    # the 2019-20 season ran to August
    return [f"{year}{m:02d}" for m in (10, 11, 12)] + [f"{year + 1}{m:02d}" for m in range(1, 9 if year == 2019 else 7)]


def _season(conn, year, until, today=None):
    """Read a season's games we don't have. Returns (games added, games still missing)."""
    season = label(year)
    done = {r[0] for r in conn.execute("SELECT event FROM shot_events WHERE season = ?", (season,))}
    todo = []
    for month in _months(year):
        if today and month > today:
            break
        payload = with_retries(lambda: B._get(B.MONTH_URL.format(month=month)), f"ESPN schedule {month}", attempts=2)
        if payload is None:
            return 0, None
        todo += [int(g["event"]) for g in B.parse_month(payload)
                 if g["status"] == B.FINAL and g["year"] == year + 1 and int(g["event"]) not in done]
    both, alone = _players(conn, season)
    if not both:
        return 0, None

    def read(event):
        try:
            return (event, *parse(B._get(B.BOX_URL.format(event=event)), event))
        except Exception:
            return None                 # tried again next time
    added, names = 0, {}
    with cf.ThreadPoolExecutor(WORKERS) as pool:
        for i in range(0, len(todo), BATCH):
            if time.time() > until:
                break
            got = [g for g in pool.map(read, todo[i:i + BATCH]) if g]
            for g in got:
                names.update(g[2])      # a few old games have shots but no box score to name the players
            _save(conn, season, got, both, alone, names)
            added += len(got)
    return added, len(todo) - added


def update(conn, minutes=10):
    """This season's games not read yet. Returns how many were added."""
    if no_network():
        return 0
    _ensure(conn)
    today = pd.Timestamp.now(tz="America/New_York").strftime("%Y%m")
    return _season(conn, int(CURRENT_SEASON[:4]), time.time() + 60 * minutes, today)[0]


def backfill(conn, minutes):
    """Past seasons, newest first, for this many minutes. Returns the seasons
    still to do."""
    if no_network():
        return []
    _ensure(conn)
    until = time.time() + 60 * minutes
    done = {r[0] for r in conn.execute("SELECT season FROM shot_seasons")}
    todo = [y for y in range(int(CURRENT_SEASON[:4]) - 1, FIRST_YEAR - 1, -1) if label(y) not in done]
    for year in list(todo):
        if time.time() > until:
            break
        added, missing = _season(conn, year, until)
        _say(f"  shots {label(year)}: {added} games added, {'?' if missing is None else missing} left")
        # a handful ESPN can't serve don't hold up the rest
        if missing is not None and missing <= 15:
            conn.execute("INSERT OR IGNORE INTO shot_seasons VALUES (?)", (label(year),))
            conn.commit()
            todo.remove(year)
    return [label(y) for y in todo]


# ---------------------------------------------------------------- reading

def zones(x, y, three):
    """NBA.com's zone, area and range for shots at x, y (tenths of a foot from
    the rim). Agrees with its own labels for 99.7% of its shots."""
    x, y, three = np.asarray(x, float), np.asarray(y, float), np.asarray(three, bool)
    d, angle = np.hypot(x, y), np.degrees(np.arctan2(x, y))
    paint = (np.abs(x) <= 80) & (y <= 137.5)
    corner = y <= 87.5
    basic = np.where(three, np.where(corner, np.where(x < 0, "Left Corner 3", "Right Corner 3"), "Above the Break 3"),
                     np.where(d <= 40, "Restricted Area", np.where(paint, "In The Paint (Non-RA)", "Mid-Range")))
    back = y > 417.5
    basic = np.where(back, "Backcourt", basic)
    wide = np.where(x < 0, "Left Side(L)", "Right Side(R)")
    wing = np.where(x < 0, "Left Side Center(LC)", "Right Side Center(RC)")
    a = np.abs(angle)
    area = np.select(
        [back, basic == "Restricted Area", np.isin(basic, ["Left Corner 3", "Right Corner 3"]), basic == "Above the Break 3",
         basic == "In The Paint (Non-RA)"],
        ["Back Court(BC)", "Center(C)", wide, np.where(a <= 18, "Center(C)", wing),
         np.where((d <= 80) | (a <= 30), "Center(C)", wide)],
        np.where(a <= 18, "Center(C)", np.where((d > 160) & (a <= 53), wing, wide)))
    rng = np.where(back, "Back Court Shot", np.where(three, "24+ ft.", np.where(d < 80, "Less Than 8 ft.",
                   np.where(d < 160, "8-16 ft.", "16-24 ft."))))
    return basic, area, rng


def load(conn, player_id, season):
    """His shots that season with the columns of the `shots` table that
    engine/shots.py uses, or None."""
    try:
        row = conn.execute("SELECT body FROM shot_charts WHERE player_id = ? AND season = ?", (int(player_id), season)).fetchone()
    except Exception:
        return None
    if not row:
        return None
    return frame(player_id, [(season, _decode(row[0]))])


def stored(conn, player_id):
    """{season: his shots as stored}, for `frame`."""
    try:
        return {s: _decode(b) for s, b in conn.execute("SELECT season, body FROM shot_charts WHERE player_id = ?", (int(player_id),))}
    except Exception:
        return {}


def frame(player_id, seasons):
    """[(season, shots as stored)] as one frame, with the columns of the `shots`
    table. Many seasons at once cost little more than one."""
    s = np.concatenate([x for _, x in seasons])
    basic, area, rng = zones(s["x"], s["y"], s["three"])
    # recorded to the nearest foot: spread within it, or the chart shows a grid
    spread = np.concatenate([np.random.default_rng(int(player_id)).integers(-4, 5, size=(2, len(x))) for _, x in seasons], axis=1)
    return pd.DataFrame({
        "player_id": int(player_id), "season": np.repeat([y for y, _ in seasons], [len(x) for _, x in seasons]).astype(object), "game_id": s["event"].astype(str), "period": s["period"].astype(int),
        "minutes_remaining": (s["left"] // 60).astype(int), "seconds_remaining": (s["left"] % 60).astype(int),
        "action_type": [ACTIONS[i] for i in s["action"]],
        "shot_type": np.where(s["three"] == 1, "3PT Field Goal", "2PT Field Goal"),
        "zone_basic": basic, "zone_area": area, "zone_range": rng,
        "distance": (np.hypot(s["x"].astype(float), s["y"].astype(float)) / 10).astype(int),
        "loc_x": s["x"].astype(int) + spread[0], "loc_y": s["y"].astype(int) + spread[1], "made": s["made"].astype(int)})


def counts(conn, player_id=None):
    """{(player id, season): shots stored}, from both sources; one player's, or everyone's."""
    out = {}
    who, args = ("", ()) if player_id is None else ("WHERE player_id = ?", (int(player_id),))
    for sql in (f"SELECT player_id, season, n FROM shot_charts {who}",
                f"SELECT player_id, season, COUNT(*) FROM shots {who} GROUP BY player_id, season"):
        try:
            for pid, season, n in conn.execute(sql, args):
                out[int(pid), season] = max(n, out.get((int(pid), season), 0))
        except Exception:
            pass
    return out
