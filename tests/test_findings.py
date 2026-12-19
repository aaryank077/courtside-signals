"""Findings tests: ages from awards and bios, and the age finding, on a small
synthetic database.

    venv/bin/python tests/test_findings.py

Offline: no nba_api calls.
"""

import os
import sqlite3
import sys
from pathlib import Path

os.environ["COURTSIDE_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import awards, findings  # noqa: E402
from engine.vocab import CURRENT_SEASON  # noqa: E402


def _season(year):
    return f"{year}-{str(year + 1)[-2:]}"


def _db():
    """MVPs: born 1950 and winning 1975-1994 (ages 25-44, rising), then a
    25-year-old every recent season. All-Stars: always 27."""
    conn = sqlite3.connect(":memory:")
    awards._tables(conn)
    conn.execute("CREATE TABLE player_bio (player_id INTEGER PRIMARY KEY, player_name TEXT, "
                 "birthdate TEXT, from_year INTEGER, to_year INTEGER, season_exp INTEGER)")
    last = int(CURRENT_SEASON[:4]) - 1
    rows, bios = [], []
    for year in range(1975, last + 1):
        old = year <= last - findings.RECENT_SEASONS
        pid = 1 if old else 1000 + year
        born = 1950 if old else year + 1 - 25
        rows.append((pid, f"P{pid}", "mvp", _season(year)))
        bios.append((pid, f"P{pid}", f"{born}-02-01", None, None, None))
        star = 5000 + year
        rows.append((star, f"S{star}", "all_star", _season(year)))
        bios.append((star, f"S{star}", f"{year + 1 - 27}-02-01", None, None, None))
    conn.executemany("INSERT INTO player_awards VALUES (?, ?, ?, ?)", rows)
    # the award fetch has covered every candidate
    conn.execute("CREATE TABLE league_games (player_id INTEGER)")
    conn.executemany("INSERT INTO league_games VALUES (?)", [(r[0],) for r in rows] * 3)
    conn.executemany("INSERT OR IGNORE INTO awards_fetched VALUES (?)", [(r[0],) for r in rows])
    conn.executemany("INSERT OR IGNORE INTO player_bio VALUES (?, ?, ?, ?, ?, ?)", bios)
    return conn


def test_ages():
    df = awards.ages(_db())
    star = df[df["grp"] == "all_star"]
    assert (star["age"].round(2) == 27.0).all(), star["age"].describe()
    first_mvp = df[(df["grp"] == "mvp") & (df["season"] == "1975-76")]["age"].iloc[0]
    assert round(first_mvp, 1) == 26.0, first_mvp  # born Feb 1950, Feb 1 1976


def test_age_groups():
    groups = {g["key"]: g for g in findings._age_groups(_db())}
    assert set(groups) == {"mvp", "all_star"}, groups.keys()
    assert groups["all_star"]["diff"] == 0.0, groups["all_star"]
    assert groups["mvp"]["now"] == 25.0 and groups["mvp"]["diff"] < 0, groups["mvp"]


def _allnba_db():
    """All-NBA, 15 a season since 1960: everyone 27 except, in the last five
    seasons, two players a season aged 36 (and two aged 22 to keep the
    average where it was)."""
    conn = _db()
    last = int(CURRENT_SEASON[:4]) - 1
    rows, bios = [], []
    pid = 20000
    for year in range(1960, last + 1):
        recent = year > last - 5
        for k in range(15):
            age = 36 if recent and k < 2 else 18 if recent and k < 4 else 27
            pid += 1
            rows.append((pid, f"A{pid}", "all_nba", _season(year)))
            bios.append((pid, f"A{pid}", f"{year + 1 - age}-02-01", None, None, None))
    conn.executemany("INSERT INTO player_awards VALUES (?, ?, ?, ?)", rows)
    conn.executemany("INSERT OR IGNORE INTO awards_fetched VALUES (?)", [(r[0],) for r in rows])
    conn.executemany("INSERT INTO league_games VALUES (?)", [(r[0],) for r in rows] * 3)
    conn.executemany("INSERT OR IGNORE INTO player_bio VALUES (?, ?, ?, ?, ?, ?)", bios)
    return conn


def test_age_story():
    from engine import ages
    s = ages.story(_allnba_db())
    w = s["windows"]
    assert round(w.iloc[-1]["mean"], 1) == 27.0, w.iloc[-1]   # the average doesn't move
    assert round(w.iloc[-1]["old_share"], 3) == round(2 / 15, 3), w.iloc[-1]
    assert "13%" in s["headline"] and "0%" in s["headline"], s["headline"]
    heads = [b["text"] for b in s["blocks"] if b["type"] == "h"]
    assert heads[:3] == ["Start with the average", "The middle and the upper quartile",
                         "Where it shows: the far end"], heads
    assert any(b["type"] == "figure" and b["chart"]["type"] == "bars" for b in s["blocks"])
    f = findings._age_finding(_allnba_db())
    assert f["article"]["blocks"] and f["chart"]["type"] == "bars", f["chart"]["type"]


def test_partial_fetch_hides_awards():
    conn = _db()
    conn.execute("DELETE FROM awards_fetched WHERE player_id >= 5000")
    assert awards.ages(conn).empty  # nothing shown until every candidate is fetched


def test_rebound_breakdown():
    import pandas as pd
    from engine import rebounding as RB
    rows = [{"season": f"{y}-{str(y + 1)[-2:]}", "top_rpg": 16.0, "available": 120.0, "top_mpg": 40.0,
             "share_on_floor": 0.16} for y in range(1976, 1980)]   # the late 1970s, post-merger
    rows += [{"season": f"{y}-{str(y + 1)[-2:]}", "top_rpg": 12.0, "available": 90.0, "top_mpg": 32.0,
              "share_on_floor": 0.20} for y in range(2020, 2026)]
    a, b, eff = RB.breakdown(pd.DataFrame(rows))
    assert round(eff["available"], 2) == -0.25 and round(eff["top_mpg"], 2) == -0.20, eff
    assert round(eff["share_on_floor"], 2) == 0.25, eff
    # the three factors multiply back to the change in per-game rebounds
    product = (1 + eff["available"]) * (1 + eff["top_mpg"]) * (1 + eff["share_on_floor"])
    assert abs(product - 0.75) < 1e-9, product
    assert RB.height_text(83.5) == "6-11.5"
    assert RB.period("1977-78") == "late 1970s" and RB.period("1985-86") == "1980s"


def test_missing_data_skips():
    conn = sqlite3.connect(":memory:")
    assert findings.findings(conn) == []


def test_breakout_split():
    """A scoring jump splits into minutes, shots per minute and points per shot,
    adding up to the whole change."""
    from engine import breakout as B
    then = {"pts": 18.0, "min": 33.0, "shots": 16.0, "pps": 18.0 / 16.0}
    now = {"pts": 28.0, "min": 35.0, "shots": 25.0, "pps": 28.0 / 25.0}
    sp = B.split(then, now)
    assert abs(sum(sp.values()) - 1) < 1e-9, sp
    assert B.main_reason(sp) == "more shots", sp


def test_point_values():
    """Four factors in points a game: an average team is zero on each."""
    import pandas as pd
    from engine import team_profile as TP
    row = dict(fgm=40, fga=88, fg3m=12, ftm=17, fta=22, oreb=10, dreb=33, tov_n=13, pts=113)
    rows = []
    for gid, (a, b) in enumerate([("AAA", "BBB"), ("BBB", "AAA")] * 3):
        r = {"game_id": gid // 2, "team": a, "opp": b, "win": a == "AAA", **row}
        r.update({f"o_{k}": v for k, v in row.items()})
        rows.append(r)
    v = TP.point_values(pd.DataFrame(rows), "AAA")
    assert all(abs(x["total"]) < 1e-9 for x in v["factors"].values()), v


def test_subject_photos():
    """A story about a changing subject gets that subject's photo, or none."""
    from engine.images import image_for
    assert image_for("breakouts", "Scottie Barnes")["src"].endswith("breakout-barnes.jpg")
    assert image_for("breakouts", "Somebody Else") is None
    assert image_for("stars_age")["src"].endswith("age.jpg")


def test_streak_math():
    """The chance of a streak is exact; three straight losses inside a season
    break a stretch, across a season break they don't."""
    import pandas as pd
    from engine import streaks as S
    assert abs(S.p_run(10, 0.5, 10) - 0.5 ** 10) < 1e-12
    assert S.p_run(5, 0.5, 6) == 0.0
    g = pd.DataFrame({"date": pd.date_range("2000-01-01", periods=8), "season": ["a"] * 4 + ["b"] * 4,
                      "wl": ["W", "W", "L", "L", "L", "W", "W", "W"]})
    assert S.no_three_run(g)["games"] == 8, S.no_three_run(g)     # L, L | L crosses seasons
    g2 = g.assign(season=["a"] * 8)
    assert S.no_three_run(g2)["games"] < 8


if __name__ == "__main__":
    failed = 0
    for test in (test_ages, test_age_groups, test_age_story, test_partial_fetch_hides_awards,
                 test_rebound_breakdown, test_missing_data_skips, test_breakout_split, test_point_values, test_subject_photos, test_streak_math):
        try:
            test()
            print(f"PASS {test.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {test.__name__}\n{e}")
    sys.exit(1 if failed else 0)
