"""Award winners and season scoring leaders, with ages, for findings like
"are NBA stars getting older?".

    venv/bin/python seed.py --awards    # ~50 minutes once; re-runs only fetch what's missing

Sources (nba_api):
- PlayerAwards, one call per player, for every player with 3+ notable games
  in league_games (see engine/history.py) plus anyone in a top-10 scoring
  season. That covers MVPs, Finals MVPs, All-Stars, All-NBA, All-Defensive and
  Defensive Player of the Year; a few All-Defensive role players with fewer
  notable games can be missed.
- LeagueLeaders, one call per season since 1946-47: the top 10 in total points.
- CommonPlayerInfo for birthdates (shared player_bio table, engine/allnba.py).

Tables:
    player_awards(player_id, player_name, award, season)
    awards_fetched(player_id)
    scoring_leaders(season, rank, player_id, player_name, pts)
"""

import sqlite3
import time

import pandas as pd

from engine.fetch import with_retries

AWARDS = {
    "NBA Most Valuable Player": "mvp",
    "NBA Finals Most Valuable Player": "finals_mvp",
    "NBA All-Star": "all_star",
    "All-NBA": "all_nba",
    "All-Defensive Team": "all_defensive",
    "NBA Defensive Player of the Year": "dpoy",
}
GROUPS = {  # key -> label, in display order
    "all_nba": "All-NBA players",
    "mvp": "MVPs",
    "all_star": "All-Stars",
    "all_defensive": "All-Defensive players",
    "top10_scorers": "Top-10 scorers",
    "finals_mvp": "Finals MVPs",
    "dpoy": "Defensive Players of the Year",
}
MIN_NOTABLE = 3
TOP_SCORERS = 10


def _tables(conn):
    conn.execute("CREATE TABLE IF NOT EXISTS player_awards "
                 "(player_id INTEGER, player_name TEXT, award TEXT, season TEXT)")
    conn.execute("CREATE TABLE IF NOT EXISTS awards_fetched (player_id INTEGER PRIMARY KEY)")
    conn.execute("CREATE TABLE IF NOT EXISTS scoring_leaders "
                 "(season TEXT, rank INTEGER, player_id INTEGER, player_name TEXT, pts REAL)")


def fetch_scoring_leaders(conn, seasons=None, pause=0.6):
    from nba_api.stats.endpoints import leagueleaders
    from engine.history import all_seasons
    _tables(conn)
    have = {r[0] for r in conn.execute("SELECT DISTINCT season FROM scoring_leaders")}
    todo = [s for s in (seasons or all_seasons()) if s not in have]
    for season in todo:
        df = with_retries(lambda: leagueleaders.LeagueLeaders(
            season=season, per_mode48="Totals", stat_category_abbreviation="PTS",
            timeout=20).get_data_frames()[0], f"scoring leaders {season}")
        if df is None or df.empty:
            continue
        top = df.sort_values("PTS", ascending=False).head(TOP_SCORERS)
        conn.executemany("INSERT INTO scoring_leaders VALUES (?, ?, ?, ?, ?)",
                         [(season, i + 1, int(r.PLAYER_ID), r.PLAYER, float(r.PTS))
                          for i, r in enumerate(top.itertuples())])
        conn.commit()
        time.sleep(pause)
    return len(todo)


def candidates(conn, min_notable=MIN_NOTABLE):
    ids = {r[0] for r in conn.execute(
        "SELECT player_id FROM league_games GROUP BY player_id HAVING COUNT(*) >= ?",
        (min_notable,))}
    ids |= {r[0] for r in conn.execute("SELECT DISTINCT player_id FROM scoring_leaders")}
    return sorted(int(i) for i in ids if i)


def _commit(conn, tries=10):
    """Commit, waiting out readers: the web server's long reads can hold the
    database past sqlite's busy timeout while a load is writing."""
    for attempt in range(tries):
        try:
            return conn.commit()
        except sqlite3.OperationalError as e:
            if "locked" not in str(e) or attempt == tries - 1:
                raise
            time.sleep(5 * (attempt + 1))


def fetch_awards(conn, ids, pause=0.6, progress=print):
    from nba_api.stats.endpoints import playerawards
    _tables(conn)
    done = {r[0] for r in conn.execute("SELECT player_id FROM awards_fetched")}
    todo = [i for i in ids if i not in done]
    progress(f"  fetching awards for {len(todo)} players...")
    for n, pid in enumerate(todo, 1):
        df = with_retries(lambda: playerawards.PlayerAwards(player_id=pid, timeout=20)
                          .get_data_frames()[0], f"awards {pid}")
        if df is not None:
            rows = [(pid, f"{r.FIRST_NAME} {r.LAST_NAME}".strip(), AWARDS[r.DESCRIPTION], r.SEASON)
                    for r in df.itertuples() if r.DESCRIPTION in AWARDS]
            conn.executemany("INSERT INTO player_awards VALUES (?, ?, ?, ?)", rows)
            conn.execute("INSERT OR IGNORE INTO awards_fetched VALUES (?)", (pid,))
            _commit(conn)
        if n % 100 == 0:
            progress(f"    {n}/{len(todo)}")
        time.sleep(pause)
    return len(todo)


def player_awards(conn, player):
    """DataFrame (award, season) for one player, or None if unknown. Fetched from
    nba_api (one call) when he has never been looked up, and for an active
    player at most once a day, so new All-Star and MVP picks arrive."""
    from datetime import date
    from engine.fetch import _last_refresh, _mark_refreshed, offline
    _tables(conn)
    pid = player["id"]
    fetched = conn.execute("SELECT 1 FROM awards_fetched WHERE player_id = ?", (pid,)).fetchone()
    stale = bool(player.get("is_active")) and \
        _last_refresh(conn, f"awards:{pid}") != date.today().isoformat()
    if not offline() and (not fetched or stale):
        from nba_api.stats.endpoints import playerawards
        df = with_retries(lambda: playerawards.PlayerAwards(player_id=pid, timeout=20)
                          .get_data_frames()[0], f"awards {pid}")
        if df is not None:
            rows = [(pid, f"{r.FIRST_NAME} {r.LAST_NAME}".strip(), AWARDS[r.DESCRIPTION], r.SEASON)
                    for r in df.itertuples() if r.DESCRIPTION in AWARDS]
            conn.execute("DELETE FROM player_awards WHERE player_id = ?", (pid,))
            conn.executemany("INSERT INTO player_awards VALUES (?, ?, ?, ?)", rows)
            conn.execute("INSERT OR IGNORE INTO awards_fetched VALUES (?)", (pid,))
            _mark_refreshed(conn, f"awards:{pid}")
            _commit(conn)
            fetched = True
    if not fetched:
        return None
    return pd.read_sql("SELECT award, season FROM player_awards WHERE player_id = ?",
                       conn, params=[pid])


def load(conn):
    from engine.allnba import _fetch_bios
    print("Top-10 scorers per season...")
    fetch_scoring_leaders(conn)
    print("Award winners...")
    fetch_awards(conn, candidates(conn))
    winners = {r[0] for r in conn.execute(
        "SELECT player_id FROM player_awards UNION SELECT player_id FROM scoring_leaders")}
    print("Birthdates...")
    _fetch_bios(conn, sorted(winners))


def complete(conn):
    """Whether every candidate's awards have been fetched (a partial fetch is
    skewed: players are fetched in id order, so recent seasons come last)."""
    try:
        done = {r[0] for r in conn.execute("SELECT player_id FROM awards_fetched")}
        return bool(done) and not (set(candidates(conn)) - done)
    except Exception:
        return False


def ages(conn):
    """One row per (group, season, player): age on February 1 of the season,
    the usual midseason reference date."""
    try:
        awards = pd.read_sql("SELECT DISTINCT player_id, player_name, award AS grp, season "
                             "FROM player_awards", conn)
        scorers = pd.read_sql("SELECT player_id, player_name, 'top10_scorers' AS grp, season "
                              "FROM scoring_leaders", conn)
        bios = pd.read_sql("SELECT player_id, birthdate FROM player_bio", conn)
    except Exception:
        return pd.DataFrame(columns=["player_id", "player_name", "grp", "season", "age"])
    if not complete(conn):
        awards = awards.iloc[0:0]
    df = pd.concat([awards, scorers], ignore_index=True)
    df = df[df["season"].str.match(r"^\d{4}-\d{2}$", na=False)]
    df = df.merge(bios, on="player_id", how="left")
    birth = pd.to_datetime(df["birthdate"], errors="coerce")
    ref = pd.to_datetime((df["season"].str[:4].astype(int) + 1).astype(str) + "-02-01")
    df["age"] = (ref - birth).dt.days / 365.25
    return df.dropna(subset=["age"]).drop(columns="birthdate")


if __name__ == "__main__":
    from schema import DB_PATH
    load(sqlite3.connect(DB_PATH))
