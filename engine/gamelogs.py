"""Every player's game log, loaded in bulk so no question waits on nba_api.

Before this, the first question about a player fetched his career one season
at a time (10-30 seconds). LeagueGameLog returns every player's games for a
whole season in one call, so the whole league since 1946-47 is about 80 calls,
once, and keeping it current is one call a day.

    venv/bin/python seed.py --gamelogs   # once, a few minutes
    refresh_current(conn)                # the server's daily background job

Tables:
    games          every regular-season player-game (same columns PlayerGameLog gave)
    gamelogs_done  (season, rows, fetched) seasons loaded
    career_totals  rebuilt from games for every player (regular season)
"""

import time
from datetime import date

import pandas as pd

from engine.fetch import offline, with_retries

CREATE_DONE = ("CREATE TABLE IF NOT EXISTS gamelogs_done "
               "(season TEXT PRIMARY KEY, rows INTEGER, fetched TEXT)")
GAME_COLS = ["game_id", "player_id", "player_name", "season_id", "game_date", "matchup", "wl",
             "min", "fgm", "fga", "fg_pct", "fg3m", "fg3a", "fg3_pct", "ftm", "fta", "ft_pct",
             "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf", "pts", "plus_minus",
             "video_available"]
TOTAL_STATS = ["min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb",
               "ast", "stl", "blk", "tov", "pf", "pts"]


def fetch_season(season):
    from nba_api.stats.endpoints import leaguegamelog
    df = with_retries(lambda: leaguegamelog.LeagueGameLog(
        season=season, player_or_team_abbreviation="P",
        season_type_all_star="Regular Season", timeout=60).get_data_frames()[0],
        f"{season} player game log")
    if df is None:
        return None
    df = df.copy()
    df.columns = [c.lower() for c in df.columns]
    # PlayerGameLog wrote dates as "Apr 09, 2019"; keep that so old queries still work
    df["game_date"] = pd.to_datetime(df["game_date"]).dt.strftime("%b %d, %Y")
    for c in GAME_COLS:
        if c not in df.columns:
            df[c] = None
    return df[GAME_COLS]


def _ensure_tables(conn):
    from schema import CREATE_GAMES_TABLE
    conn.execute(CREATE_GAMES_TABLE)
    conn.execute(CREATE_DONE)
    conn.execute("CREATE INDEX IF NOT EXISTS games_player ON games (player_id, season_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS games_game ON games (game_id)")


def store_season(conn, season, df):
    """Replace one season's games with the league-wide log."""
    sid = f"2{season[:4]}"
    conn.execute("DELETE FROM games WHERE season_id = ?", (sid,))
    df.to_sql("games", conn, if_exists="append", index=False, chunksize=5000)
    conn.execute("INSERT OR REPLACE INTO gamelogs_done VALUES (?, ?, ?)",
                 (season, len(df), date.today().isoformat()))
    # every player in it now counts as fetched, so ensure_player won't call nba_api
    today = date.today().isoformat()
    conn.executemany("INSERT OR REPLACE INTO refresh_log VALUES (?, ?)",
                     [(f"{k}:{int(p)}", today) for p in df["player_id"].unique()
                      for k in ("full", "daily")])
    conn.commit()


OFFICIAL = ["gp", "min", "pts", "reb", "ast", "stl", "blk", "fg3m", "tov", "fgm", "fga", "ftm",
            "fta", "oreb", "dreb"]


def rebuild_career_totals(conn, player_ids=None):
    """career_totals for every player (or just these). Finished seasons use the
    official season totals (season_totals_all), which fill gaps in early game
    logs; the season in progress, and stats the totals lack (3PA, fouls), come
    from games."""
    from engine.vocab import CURRENT_SEASON
    where, args = "", []
    if player_ids is not None:
        player_ids = [int(p) for p in player_ids]
        if not player_ids:
            return 0
        where = f"WHERE player_id IN ({','.join('?' * len(player_ids))})"
        args = player_ids
    sums = ", ".join(f"SUM({s}) AS {s}" for s in TOTAL_STATS)
    logs = pd.read_sql(f"SELECT player_id, season_id = ? AS current, COUNT(*) AS gp, {sums} "
                       f"FROM games {where} GROUP BY player_id, current",
                       conn, params=[f"2{CURRENT_SEASON[:4]}", *args])
    df = logs.groupby("player_id")[["gp", *TOTAL_STATS]].sum(min_count=1).reset_index()
    try:
        cond = "season != ?" + (f" AND player_id IN ({','.join('?' * len(args))})" if args else "")
        official = pd.read_sql(f"SELECT player_id, {', '.join(f'SUM({s}) AS {s}' for s in OFFICIAL)} "
                               f"FROM season_totals_all WHERE {cond} GROUP BY player_id",
                               conn, params=[CURRENT_SEASON, *args])
    except Exception:
        official = pd.DataFrame(columns=["player_id", *OFFICIAL])
    if not official.empty:
        cur = logs[logs["current"] == 1].set_index("player_id")
        off = official.set_index("player_id")
        df = df.set_index("player_id")
        have = df.index.intersection(off.index)
        for s in OFFICIAL:
            now = cur[s].reindex(have).fillna(0) if s in cur else 0
            df.loc[have, s] = off.loc[have, s].fillna(0) + now
        df = df.reset_index()
    names = pd.read_sql(f"SELECT player_id, player_name FROM games {where} "
                        "GROUP BY player_id HAVING MAX(season_id)", conn, params=args)
    df = df.merge(names.drop_duplicates("player_id"), on="player_id", how="left")
    df["league_id"], df["team_id"], df["gs"] = "00", 0, None
    for made, att, pct in (("fgm", "fga", "fg_pct"), ("fg3m", "fg3a", "fg3_pct"), ("ftm", "fta", "ft_pct")):
        df[pct] = (df[made] / df[att]).where(df[att] > 0).round(3)
    cols = ["player_id", "player_name", "league_id", "team_id", "gp", "gs", "min", "fgm", "fga",
            "fg_pct", "fg3m", "fg3a", "fg3_pct", "ftm", "fta", "ft_pct", "oreb", "dreb", "reb",
            "ast", "stl", "blk", "tov", "pf", "pts"]
    df = df[cols]
    try:
        if player_ids is None:
            conn.execute("DELETE FROM career_totals")
        else:
            conn.execute(f"DELETE FROM career_totals WHERE player_id IN ({','.join('?' * len(player_ids))})",
                         player_ids)
    except Exception:
        pass  # table doesn't exist yet
    df.to_sql("career_totals", conn, if_exists="append", index=False)
    conn.commit()
    return len(df)


def backfill(conn, seasons=None, pause=1.0, progress=print):
    """Load every season not loaded yet. Returns how many were fetched."""
    from engine.history import all_seasons
    _ensure_tables(conn)
    from engine.fetch import CREATE_REFRESH_LOG
    conn.execute(CREATE_REFRESH_LOG)
    done = {r[0] for r in conn.execute("SELECT season FROM gamelogs_done")}
    todo = [s for s in (seasons or all_seasons()) if s not in done]
    fetched = 0
    for n, season in enumerate(todo, 1):
        df = fetch_season(season)
        if df is None:
            progress(f"  {season}: couldn't fetch, will retry next run")
            continue
        store_season(conn, season, df)
        fetched += 1
        progress(f"  {season}: {len(df):,} games ({n}/{len(todo)})")
        time.sleep(pause)
    rebuild_career_totals(conn)
    return fetched


def loaded(conn):
    try:
        return conn.execute("SELECT COUNT(*) FROM gamelogs_done").fetchone()[0] > 0
    except Exception:
        return False


def refresh_current(conn):
    """Once a day: the current season for every player (one call), then
    career totals for the players in it."""
    from engine.vocab import CURRENT_SEASON
    if offline() or not loaded(conn):
        return False
    row = conn.execute("SELECT fetched FROM gamelogs_done WHERE season = ?",
                       (CURRENT_SEASON,)).fetchone()
    if row and row[0] == date.today().isoformat():
        return False
    df = fetch_season(CURRENT_SEASON)
    if df is None or df.empty:
        return False
    store_season(conn, CURRENT_SEASON, df)
    rebuild_career_totals(conn, df["player_id"].unique())
    return True
