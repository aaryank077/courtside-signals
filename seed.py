"""Pre-load data into courtside.db.

    venv/bin/python seed.py             # pre-load a few players and league stats
    venv/bin/python seed.py --all-nba   # load All-NBA selections and player ages (~4 min once)
    venv/bin/python seed.py --history   # every season's notable games since 1946-47 (~2-5 min once)
    venv/bin/python seed.py --careers   # every player's season totals since 1946-47 (~3 min once)
    venv/bin/python seed.py --teams     # every team's game results, for the Projections tab (~2 min once)
    venv/bin/python seed.py --coaches   # head coach of every game, from Wikipedia (needs --teams; ~2 min once)
    venv/bin/python seed.py --awards    # award winners, top-10 scorers and their ages (~50 min once; after --history)

Pre-loading players is optional: any player a question asks about is fetched
the first time (see engine/fetch.py). The All-NBA load is needed for
superstar / All-NBA questions; the history load for "how rare is a 46-point,
15-rebound game?" questions. Safe to re-run; it only adds what's missing.
"""

import sqlite3
import sys

from nba_api.stats.static import players

from engine import allnba
from engine.fetch import ensure_league_stats, ensure_player
from schema import CREATE_GAMES_TABLE, DB_PATH

PLAYERS = ["Stephen Curry", "Luka Dončić", "Nikola Jokić"]


def seed():
    conn = sqlite3.connect(DB_PATH, timeout=60)
    conn.execute(CREATE_GAMES_TABLE)
    for name in PLAYERS:
        print(f"Seeding {name}...")
        ensure_player(conn, players.find_players_by_full_name(name)[0])
    print("Seeding league stats...")
    ensure_league_stats(conn)
    conn.close()
    print("Done.")


def seed_all_nba():
    conn = sqlite3.connect(DB_PATH, timeout=60)
    print("Loading All-NBA selections and player bios...")
    allnba.load(conn)
    conn.close()
    print("Done.")


def seed_history():
    from engine import history
    conn = sqlite3.connect(DB_PATH, timeout=60)
    print("Loading league game logs, one season at a time...")
    fetched = history.backfill(conn)
    conn.close()
    print(f"Done: {fetched} seasons fetched.")


def seed_awards():
    from engine import awards
    conn = sqlite3.connect(DB_PATH, timeout=60)
    awards.load(conn)
    conn.close()
    print("Done.")


def seed_teams():
    from engine import team_seasons
    conn = sqlite3.connect(DB_PATH, timeout=60)
    print("Loading every team's game results...")
    team_seasons.fetch(conn)
    conn.close()
    print("Done.")


def seed_coaches():
    from engine import coaches
    conn = sqlite3.connect(DB_PATH, timeout=60)
    print("Loading each franchise's head-coach list from Wikipedia...")
    coaches.fetch_pages(conn)
    st = coaches.build(conn)
    conn.close()
    print(f"Done: {len(st)} stints, {st['matched'].mean():.0%} matched to game results exactly.")


def seed_careers():
    from engine import careers
    conn = sqlite3.connect(DB_PATH, timeout=60)
    print("Loading every player's season totals...")
    n = careers.backfill(conn)
    print(f"Heights for {careers.fetch_sizes(conn)} players.")
    conn.close()
    print(f"Done: {n} seasons fetched.")


if __name__ == "__main__":
    if "--careers" in sys.argv:
        seed_careers()
    elif "--teams" in sys.argv:
        seed_teams()
    elif "--coaches" in sys.argv:
        seed_coaches()
    elif "--awards" in sys.argv:
        seed_awards()
    elif "--all-nba" in sys.argv:
        seed_all_nba()
    elif "--history" in sys.argv:
        seed_history()
    else:
        seed()
