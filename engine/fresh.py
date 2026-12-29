"""Finished games, added within a minute or so of the final buzzer.

The daily job (update.py) still does the heavy work: stories, power rankings,
award races, forecasts. But a finished game only changes a few small tables, so
the server adds it itself instead of waiting for the next published database:

    pending(conn, live)   finished games the database doesn't have, from the live
                          scores and the schedule. A few lookups, no requests
    add(db_path, days)    read them from ESPN (one scoreboard a day, one box score
                          a game) and rewrite this season's tables

Nothing runs on a timer. The page asks when it sees `pending` (server.py,
/api/catchup), one update at a time, so an idle site does nothing and a host that
only gives a processor to requests (Cloud Run) still finishes the job. Asleep all
night, it catches up on the first visit. It takes about three seconds.

Everything is written in one transaction: a question asked meanwhile sees the
old tables or the new ones, never half. The daily job reads the last few days
again for the league's corrections, and its database replaces this one.
"""

import sqlite3
import threading
import time

import pandas as pd

from engine.vocab import CURRENT_SEASON

DAYS = 5                # how far back to look; older gaps wait for the daily job
SOON, LATER = 30, 600   # seconds before trying a game again: just finished, and after TRIES
TRIES = 10
MAX_GAMES = 40

lock = threading.Lock()
_tried = {}             # (day, home and away) -> (when last tried, how many times)


class _Held(sqlite3.Connection):
    """The season's writers each commit, and pandas undoes everything when a table it
    looks for isn't there; here only write() decides."""
    held = False

    def commit(self):
        if not self.held:
            super().commit()

    def rollback(self):
        if not self.held:
            super().rollback()


def _today():
    return pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")


def missing(conn, live=(), today=None):
    """{(day, {home, away})} finished but not stored: earlier days by the
    schedule, today's by the live scores."""
    today = today or _today()
    since = (pd.Timestamp(today) - pd.Timedelta(days=DAYS)).strftime("%Y-%m-%d")
    try:
        have = {(str(d)[:10], t) for d, t in conn.execute("SELECT game_date, team FROM team_games WHERE season = ? AND game_date >= ?", (CURRENT_SEASON, since))}
        due = {(d, frozenset((h, a))) for d, h, a in conn.execute(
            "SELECT date_est, home, away FROM schedule WHERE date_est >= ? AND date_est < ? AND substr(game_id, 1, 3) = '002'", (since, today))}
    except sqlite3.Error:
        return set()
    for g in live or ():
        if g["state"] == "post" and g.get("start"):
            due.add((pd.Timestamp(g["start"]).tz_convert("America/New_York").strftime("%Y-%m-%d"), frozenset((g["home"], g["away"]))))
    return {(d, pair) for d, pair in due if d >= since and any((d, t) not in have for t in pair)}


def _wait(game, now):
    """Seconds until a game can be tried (again)."""
    at, n = _tried.get(game, (0, 0))
    return max(0, at + (SOON if n < TRIES else LATER) - now)


def pending(conn, live=(), now=None):
    """The missing games worth asking for now. One that was postponed, or whose
    box score isn't complete yet, waits its turn."""
    now = now or time.time()
    return {g for g in missing(conn, live) if not _wait(g, now)}


def retry_in(conn, live=(), now=None):
    """Seconds until something can be tried again, or None when nothing's missing."""
    now = now or time.time()
    waits = [_wait(g, now) for g in missing(conn, live) if _tried.get(g, (0, 0))[1] < TRIES]
    return max(5, round(min(waits))) if waits else None


def read(conn, wanted):
    """The wanted games from ESPN: (player rows with ids, games, extras). Games
    that aren't final, or whose box score doesn't add up yet, are left out."""
    from engine import boxscores as B, box
    games = []
    for day in sorted({d for d, _ in wanted}):
        games += [g for g in B.parse_month(B._get(B.MONTH_URL.format(month=day.replace("-", "")))) if g["status"] == B.FINAL and (g["day"], frozenset((g["home"], g["away"]))) in wanted]
    if not games:
        return pd.DataFrame(), [], []
    have = B.stored(conn)
    sched = pd.read_sql("SELECT * FROM schedule", conn)
    B.match_games(games, sched, have)
    ids, rows, extras, got = B._team_ids(), [], [], []
    aside = sqlite3.connect(":memory:")             # nothing is written to the real one while waiting on ESPN
    for g in games[:MAX_GAMES]:
        try:
            payload = B._get(B.BOX_URL.format(event=g["event"]))
            players = B.parse_box(payload, g)
        except (OSError, ValueError, KeyError, IndexError):
            continue
        try:
            box.save(aside, g["game_id"], g["event"], payload)
        except Exception as e:                      # quarters and starters: nice to have, never in the way
            print(f"  [fresh] extras for {g['game_id']}: {e!r}", flush=True)
        rows += [{**r, "game_id": g["game_id"], "team_id": ids[r["team"]]} for r in players]
        got.append(g)
    if not rows:
        return pd.DataFrame(), [], []
    try:
        extras = aside.execute("SELECT * FROM game_extras").fetchall()
    except sqlite3.Error:
        pass
    return pd.DataFrame(B.name_players(conn, rows, have)).drop(columns=["espn_id"]), got, extras


def write(db_path, fresh, games, extras):
    """Add them to this season's tables, all at once or not at all."""
    from engine import boxscores as B, box
    conn = sqlite3.connect(db_path, timeout=60, factory=_Held)
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.held = True
        have = B.stored(conn)
        if len(have):
            fresh = pd.concat([have[~have["game_id"].isin(fresh["game_id"])], fresh], ignore_index=True)
        B.update_schedule(conn, games, pd.read_sql("SELECT * FROM schedule", conn))
        conn.execute(box.CREATE)
        conn.executemany("INSERT OR REPLACE INTO game_extras VALUES (?, ?, ?)", extras)
        B.store(conn, fresh)
        conn.held = False
        conn.commit()
    except BaseException:
        conn.held = False
        conn.rollback()
        raise
    finally:
        conn.close()


def add(db_path, wanted):
    """Add the wanted games. Returns {"games", "teams", "players"} added, empty
    if none were ready."""
    now = time.time()
    for g in wanted:
        _tried[g] = (now, _tried.get(g, (0, 0))[1] + 1)
    conn = sqlite3.connect(db_path, timeout=60)
    try:
        fresh, games, extras = read(conn, wanted)
    finally:
        conn.close()
    if not games:
        return {"games": 0, "teams": set(), "players": set()}
    out = {"games": len(games), "teams": set(fresh["team"]), "players": {int(p) for p in fresh["player_id"]}}
    write(db_path, fresh, games, extras)
    for g in games:
        _tried.pop((g["day"], frozenset((g["home"], g["away"]))), None)
    return out


def injuries(db_path):
    """The injury report again, once there's a new game to go with it."""
    from engine import injuries as I
    conn = sqlite3.connect(db_path, timeout=60)
    try:
        return I.update(conn)
    finally:
        conn.close()
