"""Every player's playoff games, one LeagueGameLog call per season.

The regular-season logs (engine/gamelogs.py) have no playoff games. This loads
them the same way: one call per season returns every player's playoff box
scores, about 80 calls for 1946-47 through last season, paced and resumable.

    venv/bin/python seed.py --playoffs   # once, a few minutes

Tables:
    playoff_games   every playoff player-game (same columns as games)
    playoffs_done   (season, rows, fetched) seasons loaded
"""

import time
from datetime import date

import pandas as pd

from engine.fetch import with_retries
from engine.gamelogs import GAME_COLS
from engine.vocab import CURRENT_SEASON

FIRST_YEAR = 1946


def _ensure(conn):
    cols = ", ".join(f"{c} {'TEXT' if c in ('player_name', 'game_date', 'matchup', 'wl', 'game_id', 'season_id') else 'REAL'}"
                     for c in GAME_COLS)
    conn.execute(f"CREATE TABLE IF NOT EXISTS playoff_games ({cols})")
    conn.execute("CREATE INDEX IF NOT EXISTS playoff_player ON playoff_games (player_id, season_id)")
    conn.execute("CREATE TABLE IF NOT EXISTS playoffs_done "
                 "(season TEXT PRIMARY KEY, rows INTEGER, fetched TEXT)")


def fetch_season(season):
    """DataFrame of every player's playoff games in a season, or None."""
    from nba_api.stats.endpoints import leaguegamelog
    df = with_retries(lambda: leaguegamelog.LeagueGameLog(
        season=season, player_or_team_abbreviation="P",
        season_type_all_star="Playoffs", timeout=60).get_data_frames()[0],
        f"{season} playoff game log")
    if df is None:
        return None
    df = df.copy()
    df.columns = [c.lower() for c in df.columns]
    df["game_date"] = pd.to_datetime(df["game_date"]).dt.strftime("%Y-%m-%d")
    for c in GAME_COLS:
        if c not in df.columns:
            df[c] = None
    return df[GAME_COLS]


def finished_seasons():
    return [f"{y}-{str(y + 1)[-2:]}" for y in range(FIRST_YEAR, int(CURRENT_SEASON[:4]))]


def backfill(conn, pause=1.5, progress=print):
    """Load every finished season's playoffs not loaded yet; returns how many."""
    _ensure(conn)
    done = {r[0] for r in conn.execute("SELECT season FROM playoffs_done")}
    todo = [s for s in finished_seasons() if s not in done]
    for n, season in enumerate(todo, 1):
        df = fetch_season(season)
        if df is not None:
            conn.execute("DELETE FROM playoff_games WHERE season_id = ?", (f"4{season[:4]}",))
            df.to_sql("playoff_games", conn, if_exists="append", index=False, chunksize=5000)
            conn.execute("INSERT OR REPLACE INTO playoffs_done VALUES (?, ?, ?)",
                         (season, len(df), date.today().isoformat()))
            conn.commit()
            progress(f"  {season}: {len(df)} player-games ({n}/{len(todo)})")
        else:
            progress(f"  {season}: failed, will retry next run")
        time.sleep(pause)
    return len(todo)
