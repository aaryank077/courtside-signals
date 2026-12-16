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
    conn.executemany("INSERT OR IGNORE INTO player_bio VALUES (?, ?, ?, ?, ?, ?)", bios)
    return conn


def test_ages():
    df = awards.ages(_db())
    star = df[df["grp"] == "all_star"]
    assert (star["age"].round(2) == 27.0).all(), star["age"].describe()
    first_mvp = df[(df["grp"] == "mvp") & (df["season"] == "1975-76")]["age"].iloc[0]
    assert round(first_mvp, 1) == 26.0, first_mvp  # born Feb 1950, Feb 1 1976


def test_age_finding():
    f = findings._age_finding(_db())
    assert f and f["id"] == "stars_age" and f["chart"]["type"] == "multiples", f
    groups = {g["key"]: g for g in f["chart"]["groups"]}
    assert set(groups) == {"mvp", "all_star"}, groups.keys()
    assert groups["all_star"]["diff"] == 0.0, groups["all_star"]
    assert groups["mvp"]["now"] == 25.0 and groups["mvp"]["diff"] < 0, groups["mvp"]
    assert f["headline"].startswith("Mostly younger: 1 of 2") or "No clear trend" in f["headline"], f["headline"]
    assert "MVPs" in f["detail"], f["detail"]


def test_missing_data_skips():
    conn = sqlite3.connect(":memory:")
    assert findings.findings(conn) == []


if __name__ == "__main__":
    failed = 0
    for test in (test_ages, test_age_finding, test_missing_data_skips):
        try:
            test()
            print(f"PASS {test.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {test.__name__}\n{e}")
    sys.exit(1 if failed else 0)
