"""Shot locations from ESPN: parsing, storing, zones, and what the comparison
tool offers. Offline, with made-up games.

    venv/bin/python tests/test_shotcharts.py
"""

import os
import sqlite3
import sys
from pathlib import Path

os.environ["COURTSIDE_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import careers, shotcharts, shots  # noqa: E402
from schema import CREATE_GAMES_TABLE  # noqa: E402


def _play(who, x, y, made=True, three=False, kind="Jump Shot", clock="5:30", **more):
    return {"type": {"text": kind}, "shootingPlay": True, "coordinate": {"x": x, "y": y}, "scoringPlay": made,
            "pointsAttempted": 3 if three else 2, "period": {"number": 2}, "clock": {"displayValue": clock},
            "participants": [{"athlete": {"id": who}}], "text": "", **more}


def _game(plays):
    return {"plays": plays, "boxscore": {"players": [{"team": {"abbreviation": "GS"}, "statistics": [
        {"athletes": [{"athlete": {"id": "30", "displayName": "Stephen Curry"}}]}]}]}}


def _db():
    conn = sqlite3.connect(":memory:")
    conn.execute(CREATE_GAMES_TABLE)
    for sid in ("22014", "22015"):
        conn.execute("INSERT INTO games (game_id, player_id, player_name, season_id, matchup, fga) "
                     "VALUES (?, 201939, 'Stephen Curry', ?, 'GSW vs. LAL', 100)", (sid, sid))
    conn.execute(careers.CREATE)
    shotcharts._ensure(conn)
    return conn


def test_parse():
    got, names = shotcharts.parse(_game([
        _play("30", 25, 0, kind="Layup Shot"), _play("30", 1, 3, three=True, made=False, clock="42.7"),
        _play("30", 25, 20, kind="Turnaround Fade Away Jump Shot"),
        _play("30", 25, 60, three=True, made=False, kind="Heave Jump Shot"),
        _play("30", 25, 15, kind="Free Throw - 1 of 2"), _play("30", -214748340, 5)]), 9)
    assert names == {"30": ("Stephen Curry", "GSW")}
    assert [s[1:3] for _, s in got] == [(0, -2), (-240, 28), (0, 198)], got
    assert [(s[5], s[6], s[7]) for _, s in got] == [(330, 1, 0), (42, 0, 1), (330, 1, 0)], got
    assert shotcharts.ACTIONS[got[2][1][3]] == "Turnaround Fadeaway Jump Shot"


def test_store_and_load():
    conn = _db()
    both, alone = shotcharts._players(conn, "2015-16")
    game = lambda event, n: (event, *shotcharts.parse(_game([_play("30", 25, 0)] * n), event))
    save = lambda *g: shotcharts._save(conn, "2015-16", g, both, alone, {"30": ("Stephen Curry", "GSW")})
    save(game(1, 3), game(2, 4))
    save(game(2, 5))                       # read again: replaced, not added twice
    df = shotcharts.load(conn, 201939, "2015-16")
    assert len(df) == 8 and set(df["zone_basic"]) == {"Restricted Area"} and df["made"].all(), df
    assert shotcharts.counts(conn) == {(201939, "2015-16"): 8}
    assert shotcharts.load(conn, 1, "2015-16") is None


def test_zones():
    basic, area, rng = shotcharts.zones([0, -230, 230, 0, 200, 0, 0, 60], [10, 20, 20, 250, 180, 100, 600, 30],
                                        [0, 1, 1, 1, 1, 0, 1, 0])
    assert list(basic) == ["Restricted Area", "Left Corner 3", "Right Corner 3", "Above the Break 3", "Above the Break 3",
                           "In The Paint (Non-RA)", "Backcourt", "In The Paint (Non-RA)"], list(basic)
    assert list(area)[3:5] == ["Center(C)", "Right Side Center(RC)"] and rng[5] == "8-16 ft.", (area, rng)


def _chart(conn, season, n):
    import numpy as np
    import zlib
    body = zlib.compress(np.array([(1, 0, 0, 0, 1, 0, 1, 0)] * n, dtype=shotcharts.SHOT).tobytes())
    conn.execute("INSERT INTO shot_charts VALUES (201939, ?, ?, ?)", (season, n, body))


def test_only_offers_what_is_there():
    conn = _db()
    cols = ", ".join(["?"] * (6 + len(careers.STATS)))
    fga = careers.STATS.index("fga")
    for season in ("2009-10", "2014-15", "2015-16"):
        stats = [0] * len(careers.STATS)
        stats[fga] = 400
        conn.execute(f"INSERT INTO season_totals_all VALUES ({cols})", (season, 201939, "Stephen Curry", "GSW", 80, 2000, *stats))
    _chart(conn, "2015-16", 390)
    _chart(conn, "2014-15", 100)           # a quarter of his shots isn't his season
    assert shots.available(conn) == {201939: ["2015-16"]}
    # a career can start late (the chart says from when), but can't have a hole in it
    played = ["2009-10", "2014-15", "2015-16"]
    assert shots.career_from(played, ["2015-16"]) == "2015-16"
    assert shots.career_from(played, ["2009-10", "2015-16"]) is None
    assert shots.career_from(played, []) is None
    row = next(r for r in shots.shot_players(conn) if r[0] == 201939)
    assert row[5:] == [["2015-16"], 1], row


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
