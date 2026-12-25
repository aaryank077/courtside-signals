"""The daily update: everything that changes when games are played.

run(conn) tries stats.nba.com first (home connections) and falls back to
ESPN's box scores (cloud servers; engine/boxscores.py). The server runs it
once a day by itself, and update.py runs it before publishing a database.
"""

import os
import time
import traceback
from contextlib import contextmanager

import pandas as pd

from engine.fetch import _say, no_network, offline
from engine.vocab import CURRENT_SEASON

SHOT_PLAYERS = 40       # this season's top scorers whose shot charts are kept current
SHOT_MAX_AGE = 3        # days

_nba = {"at": 0.0, "ok": False}


def nba_reachable():
    """Whether stats.nba.com answers this machine: one small request, 12
    seconds at most, remembered for an hour. A blocked server otherwise waits
    out three long timeouts on every call."""
    if offline():
        return False
    if time.time() - _nba["at"] > 3600:
        from nba_api.stats.endpoints import leagueleaders
        try:
            leagueleaders.LeagueLeaders(season=CURRENT_SEASON, timeout=12).get_dict()
            ok = True
        except Exception:
            ok = False
        _nba.update(at=time.time(), ok=ok)
    return _nba["ok"]


@contextmanager
def without_nba():
    """Inside, nothing tries stats.nba.com."""
    before = os.environ.get("COURTSIDE_NO_NBA")
    os.environ["COURTSIDE_NO_NBA"] = "1"
    try:
        yield
    finally:
        if before is None:
            del os.environ["COURTSIDE_NO_NBA"]
        else:
            os.environ["COURTSIDE_NO_NBA"] = before


def _step(label, fn):
    """One part of the update. A failure is reported and the rest still runs."""
    try:
        return fn()
    except Exception:
        _say(f"  {label} failed:")
        traceback.print_exc()
        return None


def _from_nba(conn):
    from engine import champions, fetch, gamelogs, history, schedule, shots, upcoming
    from engine.boxscores import TEMP_ID
    fresh = gamelogs.refresh_current(conn)
    if fresh:   # the official log has everyone's real id
        conn.execute("DELETE FROM career_totals WHERE player_id >= ?", (TEMP_ID,))
    elif not _nba_games_today(conn):
        # it answered the small test but not this. Asking for the rest would
        # wait out a long timeout on each; ESPN has it all
        return False
    _step("schedule", lambda: schedule.ensure(conn))
    _step("league history", lambda: history.ensure_season(conn, CURRENT_SEASON))
    _step("season totals", lambda: upcoming.refresh(conn))
    _step("league stats", lambda: fetch.ensure_league_stats(conn))
    _step("all-time leaders", lambda: fetch.ensure_all_time_leaders(conn))
    _step("champions", lambda: champions.build(conn, current_only=True))

    def charts():
        top = [r[0] for r in conn.execute("SELECT player_id FROM league_stats ORDER BY pts DESC LIMIT ?",
                                          (SHOT_PLAYERS,))]
        for pid in top:
            if not shots._fresh(conn, f"shots:{pid}:{CURRENT_SEASON}", CURRENT_SEASON, SHOT_MAX_AGE):
                shots.ensure_shots(conn, pid, CURRENT_SEASON, max_age_days=SHOT_MAX_AGE)
                time.sleep(0.6)
    _step("shot charts", charts)
    return fresh


def data_through(conn):
    """The last day with a game in the database, "2026-12-23", or None."""
    for sql in ("SELECT MAX(game_date) FROM team_games WHERE season = ?",
                "SELECT MAX(game_date) FROM league_games WHERE season = ?"):
        try:
            day = conn.execute(sql, (CURRENT_SEASON,)).fetchone()[0]
        except Exception:
            continue
        if day:
            return str(day)[:10]
    try:
        days = pd.read_sql("SELECT DISTINCT game_date FROM games WHERE season_id = ?", conn,
                           params=[f"2{CURRENT_SEASON[:4]}"])["game_date"]
        return pd.to_datetime(days).max().strftime("%Y-%m-%d") if len(days) else None
    except Exception:
        return None


def behind(conn, today=None):
    """Whether a scheduled game day has gone by that isn't in the data. The day
    after a game counts only once it's over, so a normal overnight gap isn't
    "behind"."""
    through = data_through(conn)
    today = pd.Timestamp(today or pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d"))
    cutoff = (today - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    try:
        n = conn.execute("SELECT COUNT(*) FROM schedule WHERE date_est > ? AND date_est < ? "
                         "AND substr(game_id, 1, 3) = '002'", (through or "", cutoff)).fetchone()[0]
    except Exception:
        return False
    return n > 0


def run(conn):
    """Bring the current season up to date. Returns
    {source: "nba" | "espn" | None, games: player-games added, data_through}."""
    if no_network():
        return {"source": None, "games": 0, "data_through": data_through(conn)}
    count = lambda: _count(conn)
    before, source = count(), None
    if nba_reachable():
        _step("stats.nba.com update", lambda: _from_nba(conn))
        # it can answer the small test and then time out on the games themselves
        source = "nba" if _nba_games_today(conn) and not behind(conn) else None
        if source is None:
            _nba.update(at=time.time(), ok=False)     # so building the stories doesn't ask it again
    if source is None:
        from engine import boxscores
        with without_nba():
            if _step("ESPN update", lambda: boxscores.refresh(conn)) is not None:
                source = "espn"
    from engine import clutch, discipline, injuries, schedule, shotcharts
    _step("injury report", lambda: injuries.update(conn))
    _step("shot locations", lambda: shotcharts.update(conn))
    _step("clutch scoring", lambda: clutch.update(conn))
    _step("technical fouls", lambda: discipline.ensure(conn))
    _step("team logos", lambda: schedule.logos(say=lambda *_: None))
    conn.commit()
    return {"source": source, "games": count() - before, "data_through": data_through(conn)}


def _nba_games_today(conn):
    """Whether this season's games came from NBA.com today."""
    from datetime import date
    try:
        row = conn.execute("SELECT fetched FROM gamelogs_done WHERE season = ?", (CURRENT_SEASON,)).fetchone()
    except Exception:
        return False
    return bool(row) and row[0] == date.today().isoformat()


def _count(conn):
    try:
        return conn.execute("SELECT COUNT(*) FROM games").fetchone()[0]
    except Exception:
        return 0


def check():
    """[(source, "ok" or what went wrong)] for each site the update reads."""
    from engine import boxscores
    out = []

    def attempt(name, fn):
        started = time.time()
        try:
            fn()
            out.append((name, f"ok ({time.time() - started:.1f}s)"))
        except Exception as e:
            out.append((name, f"FAILED: {type(e).__name__}: {str(e)[:120]}"))

    def nba():
        from nba_api.stats.endpoints import leaguegamelog
        df = leaguegamelog.LeagueGameLog(season=CURRENT_SEASON, timeout=20).get_data_frames()[0]
        if df.empty:
            raise ValueError("no games returned")

    def espn():
        today = pd.Timestamp.now(tz="America/New_York").tz_localize(None)
        done = []
        for month in reversed(boxscores.months(today)):
            done = [g for g in boxscores.parse_month(boxscores._get(boxscores.MONTH_URL.format(month=month)))
                    if g["status"] == boxscores.FINAL]
            if done:
                break
        if not done:
            raise ValueError("no finished games found")
        last = max(done, key=lambda g: g["start_utc"])
        boxscores.parse_box(boxscores._get(boxscores.BOX_URL.format(event=last["event"])), last)

    attempt("stats.nba.com", nba)
    attempt("ESPN", espn)
    return out
