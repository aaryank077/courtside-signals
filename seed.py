"""Pre-load data into courtside.db.

    venv/bin/python seed.py             # pre-load a few players and league stats
    venv/bin/python seed.py --all-nba   # load All-NBA selections and player ages (~4 min once)
    venv/bin/python seed.py --history   # every season's notable games since 1946-47 (~2-5 min once)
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
    conn = sqlite3.connect(DB_PATH)
    conn.execute(CREATE_GAMES_TABLE)
    for name in PLAYERS:
        print(f"Seeding {name}...")
        ensure_player(conn, players.find_players_by_full_name(name)[0])
    print("Seeding league stats...")
    ensure_league_stats(conn)
    conn.close()
    print("Done.")


def seed_all_nba():
    conn = sqlite3.connect(DB_PATH)
    print("Loading All-NBA selections and player bios...")
    allnba.load(conn)
    conn.close()
    print("Done.")


def seed_history():
    from engine import history
    conn = sqlite3.connect(DB_PATH)
    print("Loading league game logs, one season at a time...")
    fetched = history.backfill(conn)
    conn.close()
    print(f"Done: {fetched} seasons fetched.")


def seed_awards():
    from engine import awards
    conn = sqlite3.connect(DB_PATH)
    awards.load(conn)
    conn.close()
    print("Done.")


if __name__ == "__main__":
    if "--awards" in sys.argv:
        seed_awards()
    elif "--all-nba" in sys.argv:
        seed_all_nba()
    elif "--history" in sys.argv:
        seed_history()
    else:
        seed()
