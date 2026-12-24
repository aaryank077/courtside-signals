"""Every player's regular-season totals, season by season, for career-total
questions like "how many years until the assists record is broken?".

    venv/bin/python seed.py --careers   # one nba_api call per season (~3 minutes once)

Source: LeagueLeaders (Totals), which lists every player who appeared that
season. nba_api returns nothing for a few seasons before 1951, so careers that
began in the 1940s are a little short; nothing here depends on them.

Tables:
    season_totals_all(season, player_id, player_name, team, gp, min, pts, reb,
                      ast, stl, blk, fg3m, tov, fgm, fga, ftm, fta, oreb, dreb)
    player_size(player_id, height_in, weight, position)  (PlayerIndex, one call)
"""

import time

import pandas as pd

from engine.fetch import with_retries

STATS = ["pts", "reb", "ast", "stl", "blk", "fg3m", "tov",
         "fgm", "fga", "ftm", "fta", "oreb", "dreb"]
CREATE = ("CREATE TABLE IF NOT EXISTS season_totals_all (season TEXT, player_id INTEGER, "
          "player_name TEXT, team TEXT, gp REAL, min REAL, "
          + ", ".join(f"{s} REAL" for s in STATS) + ")")
CREATE_SIZE = ("CREATE TABLE IF NOT EXISTS player_size (player_id INTEGER PRIMARY KEY, "
               "height_in REAL, weight REAL, position TEXT)")
CREATE_DONE = "CREATE TABLE IF NOT EXISTS season_totals_done (season TEXT PRIMARY KEY, rows INTEGER)"


def fetch_season(season):
    from nba_api.stats.endpoints import leagueleaders
    return with_retries(lambda: leagueleaders.LeagueLeaders(
        season=season, per_mode48="Totals", stat_category_abbreviation="PTS",
        timeout=30).get_data_frames()[0], f"season totals {season}")


def store_season(conn, season, rows):
    """Replace one season's totals; rows are in season_totals_all's column order."""
    conn.execute(CREATE)
    conn.execute(CREATE_DONE)
    conn.execute("DELETE FROM season_totals_all WHERE season = ?", (season,))
    conn.executemany(f"INSERT INTO season_totals_all VALUES ({', '.join('?' * (6 + len(STATS)))})", rows)
    conn.execute("INSERT OR REPLACE INTO season_totals_done VALUES (?, ?)", (season, len(rows)))
    conn.commit()


def backfill(conn, seasons=None, refresh_current=True, pause=0.6):
    """Fetch seasons not stored yet (and the current one, which is still going)."""
    from engine.history import all_seasons
    from engine.vocab import CURRENT_SEASON
    conn.execute(CREATE)
    conn.execute(CREATE_DONE)
    done = {r[0] for r in conn.execute("SELECT season FROM season_totals_done")}
    todo = [s for s in (seasons or all_seasons())
            if s not in done or (refresh_current and s == CURRENT_SEASON)]
    for season in todo:
        df = fetch_season(season)
        if df is None:
            continue
        store_season(conn, season, [(season, int(r.PLAYER_ID), r.PLAYER, r.TEAM, r.GP, r.MIN,
                                     *[getattr(r, s.upper()) for s in STATS]) for r in df.itertuples()])
        time.sleep(pause)
    return len(todo)


def _inches(height):
    try:
        feet, inches = str(height).split("-")
        return int(feet) * 12 + int(inches)
    except ValueError:
        return None


def fetch_sizes(conn):
    """Height, weight and position for every player in nba_api's index (one call)."""
    from nba_api.stats.endpoints import playerindex
    from engine.vocab import CURRENT_SEASON
    df = with_retries(lambda: playerindex.PlayerIndex(
        season=CURRENT_SEASON, historical_nullable=1, timeout=60).get_data_frames()[0], "player index")
    if df is None:
        return 0
    conn.execute(CREATE_SIZE)
    conn.executemany("INSERT OR REPLACE INTO player_size VALUES (?, ?, ?, ?)",
                     [(int(r.PERSON_ID), _inches(r.HEIGHT),
                       float(r.WEIGHT) if str(r.WEIGHT).strip() not in ("", "None") else None,
                       r.POSITION) for r in df.itertuples()])
    conn.commit()
    return len(df)


def load(conn):
    """Every player's season totals (cached until the table changes)."""
    from engine.frames import cached
    return cached(conn, "season_totals_all", ["season_totals_all"], lambda: _load(conn))


def _load(conn):
    from engine.frames import read_table
    try:
        df = read_table(conn, "season_totals_all")
    except Exception:
        return pd.DataFrame()
    for col in ["gp", "min", *STATS]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def births(conn):
    """player_id -> birth year as a fraction (1998.4), from player_bio where known."""
    from engine.frames import cached
    return cached(conn, "births", ["player_bio"], lambda: _births(conn))


def _births(conn):
    try:
        rows = conn.execute("SELECT player_id, birthdate FROM player_bio WHERE birthdate IS NOT NULL")
    except Exception:
        return {}
    out = {}
    for pid, date in rows:
        try:
            year, month = int(date[:4]), int(date[5:7])
            out[int(pid)] = year + (month - 1) / 12
        except (TypeError, ValueError):
            continue
    return out
