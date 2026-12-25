"""Christmas, expansion and playoff-recap stories, and the team-without-a-player
answer, on small made-up seasons. Offline.

    venv/bin/python tests/test_stories.py
"""

import os
import sqlite3
import sys
import tempfile
from pathlib import Path

os.environ["COURTSIDE_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from engine import christmas, franchises, handlers, recap, team_seasons  # noqa: E402
from engine.vocab import CURRENT_SEASON  # noqa: E402

IDS = {"AAA": 1, "BBB": 2, "CCC": 3, "DDD": 4}


def _team_games(conn, rows):
    """rows: (season, date, winner, loser, points, points)"""
    conn.execute(team_seasons.CREATE)
    for n, (season, day, w, l, pw, pl) in enumerate(rows):
        for me, other, wl, a, b in ((w, l, "W", pw, pl), (l, w, "L", pl, pw)):
            conn.execute("INSERT INTO team_games VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                         (season, f"g{n}", day, IDS.get(me, me), me, f"{me} vs. {other}", wl, a, a - b))


def _playoffs(conn, rows):
    """rows: (season start year, date, game id, winner, loser, winner's line, loser's line);
    a line is (points, fgm, fg3m, ftm)"""
    out = []
    for y, day, gid, w, l, a, b in rows:
        for me, other, wl, (pts, fgm, fg3m, ftm) in ((w, l, "W", a), (l, w, "L", b)):
            out.append({"season_id": f"4{y}", "game_date": day, "game_id": gid, "matchup": f"{me} vs. {other}", "wl": wl,
                        "player_name": f"Star {me}", "pts": pts, "fgm": fgm, "fga": 2 * fgm, "fg3m": fg3m, "fg3a": 20,
                        "ftm": ftm, "fta": ftm, "oreb": 5, "tov": 10, "reb": 10, "ast": 5})
    pd.DataFrame(out).to_sql("playoff_games", conn, if_exists="append", index=False)


def test_christmas_counts():
    conn = sqlite3.connect(":memory:")
    line = (100, 40, 10, 10)
    _playoffs(conn, [(2001, "2002-06-10", "x1", "AAA", "BBB", line, line),     # Finals: A over B
                     (2002, "2003-06-10", "x2", "CCC", "AAA", line, line)])    # then C over A
    _team_games(conn, [("2001-02", "2001-12-25", "BBB", "AAA", 99, 90),        # that season's Finals, early
                       ("2002-03", "2002-12-25", "BBB", "AAA", 101, 95),       # last June's Finals again
                       ("2002-03", "2002-12-26", "CCC", "DDD", 90, 80),
                       ("2003-04", "2003-12-25", "CCC", "DDD", 90, 80)])       # A, the runner-up, is left out
    f = christmas.facts(conn)
    assert [(r["year"], r["champ"], r["score"], r["champ_won"]) for r in f["rematches"]] == \
        [(2002, "AAA", "101-95", False)], f["rematches"]
    assert [(r["year"], r["winner"], r["champ_won"]) for r in f["previews"]] == [(2001, "BBB", False)], f["previews"]
    assert [(r["year"], r["team"], r["role"]) for r in f["left_out"]] == [(2003, "AAA", "runner-up")], f["left_out"]
    # the same season's finalists: C won in 2002-03 without a Christmas game
    assert [(r["season"], r["team"], r["role"]) for r in f["unseen"]] == [("2002-03", "CCC", "champion")], f["unseen"]
    assert (f["champ_w"], f["champ_l"], f["chances"]) == (1, 1, 4), f


def test_christmas_odds():
    conn = sqlite3.connect(":memory:")
    line = (100, 40, 10, 10)
    _playoffs(conn, [(2010, "2011-06-10", "x1", "AAA", "BBB", line, line)])       # A, left off, beats B, who played
    rows = [("2010-11", f"2010-11-{i:02d}", *(("AAA", "CCC") if i % 2 else ("BBB", "DDD")), 100, 90) for i in range(1, 25)]
    _team_games(conn, rows + [("2010-11", "2010-12-25", "BBB", "DDD", 100, 90)])
    old, christmas.TOP = christmas.TOP, 2
    try:
        o = christmas.odds(conn)
    finally:
        christmas.TOP = old
    assert o["top"] == {True: {"teams": 1, "titles": 0, "finals": 1}, False: {"teams": 1, "titles": 1, "finals": 1}}, o
    assert o["all"][False] == {"teams": 2, "titles": 1, "finals": 1} and o["seasons"] == 1, o


def test_recap():
    conn = sqlite3.connect(":memory:")
    # three close wins and one loss: the close games decided it
    close = [(2001, f"2002-06-0{i}", f"c{i}", "AAA", "BBB", (100, 40, 10, 10), (98, 39, 10, 10)) for i in (1, 2, 3)]
    _playoffs(conn, close + [(2001, "2002-06-04", "c4", "BBB", "AAA", (120, 45, 15, 15), (90, 40, 5, 5))])
    r = recap.series(conn, "BBB", "AAA", "2001-02")
    assert (r["winner"], r["w"], r["l"], r["round"]) == ("AAA", 3, 1, "Finals"), r
    assert recap.decided(r, lambda t: t) == \
        "Close games: 3 of the 4 were decided by 5 points or fewer, and the AAA won 3 of them by a combined 6 points."
    # one-sided on threes
    conn = sqlite3.connect(":memory:")
    _playoffs(conn, [(2001, f"2002-06-0{i}", f"d{i}", "AAA", "BBB", (110, 40, 20, 10), (90, 40, 0, 10)) for i in (1, 2)])
    r = recap.series(conn, "AAA", "BBB", "2001-02")
    assert r["parts"] == {"threes": 120.0, "twos": -80.0, "free throws": 0.0} and r["margin"] == 40, r
    assert "by 120 on threes, just enough to cover 80 the other way on twos" in recap.decided(r, lambda t: t)
    assert recap.series(conn, "AAA", "CCC", "2001-02") is None


def test_expansion_table():
    conn = sqlite3.connect(":memory:")
    bucks = 1610612749
    _team_games(conn, [("1968-69", f"1968-11-{i:02d}", 5 if i > 3 else bucks, bucks if i > 3 else 5, 100, 90)
                       for i in range(1, 11)]                                  # 3-7 in year one
                + [("1969-70", f"1969-11-{i:02d}", bucks, 5, 100, 90) for i in range(1, 11)])
    t = franchises.expansion(conn)
    row = t[t["team"] == "Milwaukee Bucks"].iloc[0]
    assert (row["w"], row["l"], row["y1"], row["y2"], row["winning"]) == (3, 7, 0.3, 1.0, 2), row


def test_record_without():
    path = Path(tempfile.mkdtemp()) / "t.db"
    conn = sqlite3.connect(path)
    y = CURRENT_SEASON[:4]
    _team_games(conn, [(CURRENT_SEASON, f"{y}-11-0{i}", "LAL", "BOS", 100, 90) if i < 4 else
                       (CURRENT_SEASON, f"{y}-11-0{i}", "BOS", "LAL", 100, 90) for i in range(1, 7)])
    from schema import CREATE_GAMES_TABLE
    conn.execute(CREATE_GAMES_TABLE)
    for i in (1, 2, 4):                    # he plays two wins and a loss, and misses a win and two losses
        conn.execute("INSERT INTO games (game_id, player_id, player_name, season_id, game_date, matchup, wl, pts) "
                     "VALUES (?, 1629029, 'Luka Dončić', ?, ?, 'LAL vs. BOS', ?, 30)",
                     (f"g{i - 1}", f"2{y}", f"Nov 0{i}, {y}", "W" if i < 4 else "L"))
    conn.commit()
    conn.close()
    old, handlers.DB_PATH = handlers.DB_PATH, path
    try:
        from engine.parser import ask
        r = ask("Lakers without Luka")
        assert r["category"] == "without" and "1-2 without Luka Dončić this season and 2-1 with him" in r["answer"], r["answer"]
    finally:
        handlers.DB_PATH = old


def test_former_teams():
    path = Path(tempfile.mkdtemp()) / "t.db"
    conn = sqlite3.connect(path)
    from schema import CREATE_GAMES_TABLE
    conn.execute(CREATE_GAMES_TABLE)
    # CLE, then MIA, then back to CLE: Cleveland is a former team only in between
    for n, (sid, day, match, wl) in enumerate([
            ("22009", "Nov 01, 2009", "CLE @ MIA", "W"), ("22010", "Dec 02, 2010", "MIA @ CLE", "W"),
            ("22010", "Dec 05, 2010", "MIA vs. CLE", "L"), ("22010", "Dec 07, 2010", "MIA vs. BOS", "W"),
            ("22014", "Dec 25, 2014", "CLE @ MIA", "L")]):
        conn.execute("INSERT INTO games (game_id, player_id, player_name, season_id, game_date, matchup, wl, pts, reb, ast) "
                     "VALUES (?, 2544, 'LeBron James', ?, ?, ?, ?, 20, 5, 5)", (f"g{n}", sid, day, match, wl))
    conn.commit()
    conn.close()
    old, handlers.DB_PATH = handlers.DB_PATH, path
    try:
        r = handlers.former_teams({"player": "LeBron James"})
        assert r["answer"] == "LeBron James's teams are 1-2 against his former teams.", r["answer"]
        assert sorted(zip(r["table"]["w"], r["table"]["l"])) == [(0, 1), (1, 1)], r["table"]
    finally:
        handlers.DB_PATH = old


if __name__ == "__main__":
    import traceback
    failed = 0
    for name, test in list(globals().items()):
        if not name.startswith("test_"):
            continue
        try:
            test()
            print(f"PASS {name}")
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    sys.exit(1 if failed else 0)
