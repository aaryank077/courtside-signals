"""Pre-load data into courtside.db.

    venv/bin/python seed.py             # pre-load a few players and league stats
    venv/bin/python seed.py --all-nba   # load All-NBA selections and player ages (~4 min once)
    venv/bin/python seed.py --history   # every season's notable games since 1946-47 (~2-5 min once)
    venv/bin/python seed.py --careers   # every player's season totals since 1946-47 (~3 min once)
    venv/bin/python seed.py --teams     # every team's game results, for the Projections tab (~2 min once)
    venv/bin/python seed.py --coaches   # head coach of every game, from Wikipedia (needs --teams; ~2 min once)
    venv/bin/python seed.py --advanced bballref.zip  # Basketball-Reference PER/WS/BPM (Kaggle download)
    venv/bin/python seed.py --playoffs  # every player's playoff games (~80 nba_api calls once)
    venv/bin/python seed.py --champions # NBA champions by season (archive.zip + ~12 nba_api calls)
    venv/bin/python seed.py --awards    # award winners, top-10 scorers and their ages (~50 min once; after --history)

Pre-loading players is optional: any player a question asks about is fetched
the first time (see engine/fetch.py). The All-NBA load is needed for
superstar / All-NBA questions; the history load for "how rare is a 46-point,
15-rebound game?" questions. Safe to re-run; it only adds what's missing.
"""

import sqlite3
import time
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


def seed_bios(path):
    """Birthdates from a downloaded CSV (e.g. common_player_info.csv), so the
    league-wide age story doesn't need one NBA.com request per player. Needs
    an id column (person_id / player_id) and a birthdate column; rows already
    in player_bio are kept."""
    import pandas as pd
    df = pd.read_csv(path, low_memory=False)
    cols = {c.lower(): c for c in df.columns}
    pick = lambda *names: next((cols[n] for n in names if n in cols), None)
    pid, born = pick("person_id", "player_id", "id"), pick("birthdate", "birth_date", "born")
    if not pid or not born:
        sys.exit(f"Need an id and a birthdate column; found {list(df.columns)}")
    name = pick("display_first_last", "player_name", "full_name", "name")
    first, last = pick("from_year"), pick("to_year")
    conn = sqlite3.connect(DB_PATH, timeout=60)
    conn.execute("""CREATE TABLE IF NOT EXISTS player_bio (
        player_id INTEGER PRIMARY KEY, player_name TEXT, birthdate TEXT,
        from_year INTEGER, to_year INTEGER, season_exp INTEGER)""")
    have = {r[0] for r in conn.execute("SELECT player_id FROM player_bio")}
    dates = pd.to_datetime(df[born], errors="coerce")
    num = lambda v: int(v) if pd.notna(v) else None
    added = 0
    for i, row in df.iterrows():
        try:
            player = int(row[pid])
        except (TypeError, ValueError):
            continue
        if player in have or pd.isna(dates[i]):
            continue
        conn.execute("INSERT INTO player_bio VALUES (?, ?, ?, ?, ?, NULL)",
                     (player, row[name] if name else None, dates[i].strftime("%Y-%m-%d"),
                      num(row[first]) if first else None, num(row[last]) if last else None))
        have.add(player)
        added += 1
    conn.commit()
    missing = conn.execute("""SELECT COUNT(DISTINCT player_id) FROM season_totals_all
        WHERE min > 0 AND player_id NOT IN (SELECT player_id FROM player_bio)""").fetchone()[0]
    print(f"Added {added} birthdates; {missing} players with minutes still have none.")


def seed_bios_espn():
    """Birthdates for current players from ESPN's public team rosters (30
    requests), matched to NBA.com ids by name, for players missing from
    player_bio. Fills recent seasons that downloaded files don't reach."""
    import unicodedata
    from engine.discourse import _get_json
    norm = lambda n: " ".join(w for w in "".join(
        c for c in unicodedata.normalize("NFKD", n.lower()) if c.isalnum() or c == " ").split()
        if w not in {"jr", "sr", "ii", "iii", "iv"})
    conn = sqlite3.connect(DB_PATH, timeout=60)
    missing = {}
    for pid, name in conn.execute("""SELECT DISTINCT player_id, player_name FROM season_totals_all
            WHERE min > 0 AND player_id NOT IN (SELECT player_id FROM player_bio)"""):
        missing.setdefault(norm(name), set()).add(pid)
    added = 0
    for team in range(1, 31):
        try:
            data = _get_json(f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams/{team}/roster")
        except Exception as e:
            print(f"  team {team}: {e}")
            continue
        for a in data.get("athletes", []):
            ids = missing.get(norm(a.get("fullName", "")), set())
            born = (a.get("dateOfBirth") or "")[:10]
            if len(ids) == 1 and born:
                pid = ids.pop()
                conn.execute("INSERT OR IGNORE INTO player_bio VALUES (?, ?, ?, NULL, NULL, NULL)",
                             (pid, a["fullName"], born))
                added += 1
        time.sleep(0.5)
    conn.commit()
    print(f"Added {added} birthdates from ESPN rosters.")


def seed_advanced(path):
    from engine import advanced
    conn = sqlite3.connect(DB_PATH, timeout=60)
    n = advanced.load(conn, path)
    print(f"Loaded {n} player-seasons of advanced stats.")
    from engine import primes
    rows, players = primes.build(conn, path)
    conn.close()
    print(f"Built best-primes data: {rows} seasons for {players} players.")


def seed_playoffs():
    from engine import playoffs
    conn = sqlite3.connect(DB_PATH, timeout=60)
    print("Loading every player's playoff games, one season at a time...")
    n = playoffs.backfill(conn)
    conn.close()
    print(f"Done: {n} seasons fetched.")


def seed_champions():
    from engine import champions
    conn = sqlite3.connect(DB_PATH, timeout=60)
    print("Finding each season's champion (archive.zip, then nba_api for the gaps)...")
    n = champions.build(conn)
    conn.close()
    print(f"Done: {n} seasons added.")


def seed_gamelogs():
    from engine import gamelogs
    conn = sqlite3.connect(DB_PATH, timeout=60)
    print("Loading every player's games, one season at a time...")
    n = gamelogs.backfill(conn)
    conn.close()
    print(f"Done: {n} seasons fetched; career totals rebuilt.")


if __name__ == "__main__":
    if "--advanced" in sys.argv:
        seed_advanced(sys.argv[sys.argv.index("--advanced") + 1])
    elif "--playoffs" in sys.argv:
        seed_playoffs()
    elif "--champions" in sys.argv:
        seed_champions()
    elif "--gamelogs" in sys.argv:
        seed_gamelogs()
    elif "--bios-espn" in sys.argv:
        seed_bios_espn()
    elif "--bios" in sys.argv:
        seed_bios(sys.argv[sys.argv.index("--bios") + 1])
    elif "--careers" in sys.argv:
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
