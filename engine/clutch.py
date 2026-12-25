"""Clutch numbers from ESPN's play-by-play: the last five minutes of the fourth
quarter or overtime, with the score within five points.

    update(conn)              # this season's new games (daily)
    backfill(conn, minutes)   # past seasons, newest first, picking up where it stopped
    season(conn, "2026-27")   # one row per player

Tables:
    clutch        (season, event, player_id, pts, fgm, fga, ftm, fta)
    clutch_games  (season, event, clutch, day): games read; clutch = 1 if any of it was close late
"""

import concurrent.futures as cf
import time

import pandas as pd

from engine import boxscores as B
from engine import shotcharts as SC
from engine.discipline import _key
from engine.fetch import _say, no_network, with_retries
from engine.vocab import CURRENT_SEASON

LAST, WITHIN = 300, 5           # seconds left, points apart
FIRST_YEAR = 2002
CREATE = ("CREATE TABLE IF NOT EXISTS clutch (season TEXT, event INTEGER, player_id INTEGER, pts INTEGER, fgm INTEGER, "
          "fga INTEGER, ftm INTEGER, fta INTEGER, PRIMARY KEY (season, event, player_id))",
          "CREATE TABLE IF NOT EXISTS clutch_games (season TEXT, event INTEGER, clutch INTEGER, day TEXT, PRIMARY KEY (season, event))")


def _left(play):
    m, _, s = play.get("clock", {}).get("displayValue", "0:00").rpartition(":")
    return float(m or 0) * 60 + float(s or 0)


def parse(payload):
    """One game file -> (whether it had clutch time, {ESPN player id: [pts, fgm, fga, ftm, fta]}).
    A play counts by the score before it, so the shot that ends a close game counts."""
    out, close, gap = {}, False, 0
    for p in payload.get("plays") or []:
        late = p.get("period", {}).get("number", 0) >= 4 and _left(p) <= LAST
        if late and abs(gap) <= WITHIN:
            close = True
            who = (p.get("participants") or [{}])[0].get("athlete", {}).get("id")
            free = "Free Throw" in p.get("type", {}).get("text", "")
            if who and (free or p.get("shootingPlay")):
                line, made = out.setdefault(who, [0] * 5), bool(p.get("scoringPlay"))
                line[0] += (p.get("scoreValue") or 0) if made else 0
                line[3 if free else 1] += made
                line[4 if free else 2] += 1
        if p.get("homeScore") is not None and p.get("awayScore") is not None:
            gap = p["homeScore"] - p["awayScore"]
    return close, out


def _season(conn, year, until, today=None):
    """Read a season's games we don't have: (added, still missing)."""
    season = SC.label(year)
    done = {r[0] for r in conn.execute("SELECT event FROM clutch_games WHERE season = ?", (season,))}
    todo = []
    for month in SC._months(year):
        if today and month > today:
            break
        payload = with_retries(lambda: B._get(B.MONTH_URL.format(month=month)), f"ESPN schedule {month}", attempts=2)
        if payload is None:
            return 0, None
        todo += [(int(g["event"]), g["day"]) for g in B.parse_month(payload)
                 if g["status"] == B.FINAL and g["year"] == year + 1 and int(g["event"]) not in done]
    both, alone = SC._players(conn, season)
    if not both:
        return 0, None

    def read(game):
        event, day = game
        try:
            d = B._get(B.BOX_URL.format(event=event))
            return event, day, parse(d), SC.parse({"boxscore": d.get("boxscore", {})}, event)[1]
        except Exception:
            return None
    added, names = 0, {}
    with cf.ThreadPoolExecutor(SC.WORKERS) as pool:
        for i in range(0, len(todo), SC.BATCH):
            if time.time() > until:
                break
            got = [g for g in pool.map(read, todo[i:i + SC.BATCH]) if g]
            for event, day, (close, lines), who in got:
                names.update(who)
                for espn, line in lines.items():
                    name, team = names.get(espn, ("", ""))
                    pid = both.get((_key(name), team)) or alone.get(_key(name))
                    if pid is not None:
                        conn.execute("INSERT OR REPLACE INTO clutch VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (season, event, pid, *line))
                conn.execute("INSERT OR REPLACE INTO clutch_games VALUES (?, ?, ?, ?)", (season, event, int(close), day))
            conn.commit()
            added += len(got)
    return added, len(todo) - added


def update(conn, minutes=10):
    if no_network():
        return 0
    for sql in CREATE:
        conn.execute(sql)
    today = pd.Timestamp.now(tz="America/New_York").strftime("%Y%m")
    return _season(conn, int(CURRENT_SEASON[:4]), time.time() + 60 * minutes, today)[0]


def complete(conn):
    """Finished seasons with (nearly) every game read."""
    try:
        return {s for s, n in conn.execute("SELECT season, COUNT(*) FROM clutch_games GROUP BY season")
                if n >= 0.98 * (conn.execute("SELECT COUNT(DISTINCT game_id) FROM team_games WHERE season = ?", (s,)).fetchone()[0] or 1e9)
                and s != CURRENT_SEASON}
    except Exception:
        return set()


def backfill(conn, minutes):
    """Past seasons for this many minutes. Returns the seasons still to do."""
    if no_network():
        return []
    for sql in CREATE:
        conn.execute(sql)
    until, done = time.time() + 60 * minutes, complete(conn)
    todo = [y for y in range(int(CURRENT_SEASON[:4]) - 1, FIRST_YEAR - 1, -1) if SC.label(y) not in done]
    for year in list(todo):
        if time.time() > until:
            break
        added, missing = _season(conn, year, until)
        _say(f"  clutch {SC.label(year)}: {added} games added, {'?' if missing is None else missing} left")
        if missing is not None and missing <= 25:
            todo.remove(year)
    return [SC.label(y) for y in todo]


def points(conn, first, last, day=None):
    """{(season's start year, player id): clutch points}. Seasons not fully
    read are left out. day: only up to that month and day, as "12-23"."""
    have = complete(conn) | {CURRENT_SEASON}
    out = {}
    for y in range(first, last + 1):
        s = SC.label(y)
        if s not in have:
            continue
        cut = f"{y if not day or day >= '09' else y + 1}-{day}" if day else "9999"
        for pid, pts in conn.execute("SELECT c.player_id, SUM(c.pts) FROM clutch c JOIN clutch_games g ON g.season = c.season AND "
                                     "g.event = c.event WHERE c.season = ? AND g.day <= ? GROUP BY c.player_id", (s, cut)):
            out[y, pid] = pts
    return out


def season(conn, label):
    """This season's clutch scorers: pts, shooting, games with any, most points first."""
    try:
        d = pd.read_sql("SELECT player_id, SUM(pts) AS pts, SUM(fgm) AS fgm, SUM(fga) AS fga, SUM(ftm) AS ftm, SUM(fta) AS fta, "
                        "COUNT(*) AS games FROM clutch WHERE season = ? GROUP BY player_id", conn, params=[label])
    except pd.errors.DatabaseError:
        return pd.DataFrame()
    d["ts"] = d["pts"] / (2 * (d["fga"] + 0.44 * d["fta"])).clip(lower=1)
    d["rank"] = d["pts"].rank(ascending=False, method="min").astype(int)
    return d.sort_values("pts", ascending=False).reset_index(drop=True)
