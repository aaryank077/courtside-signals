"""Rate limit and bulk game-log tests (offline, synthetic).

    venv/bin/python tests/test_ratelimit.py
"""

import os
import sqlite3
import sys
from pathlib import Path

os.environ["COURTSIDE_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from engine import gamelogs, ratelimit  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_per_minute_and_day():
    clock = Clock()
    lim = ratelimit.Limiter({"ask": [(3, 60), (5, 86400)]}, clock=clock)
    assert [lim.check("ask", "a") for _ in range(3)] == [None, None, None]
    wait = lim.check("ask", "a")
    assert wait and 1 <= wait <= 60, wait
    assert lim.check("ask", "b") is None          # other visitors unaffected
    clock.t += 61
    assert lim.check("ask", "a") is None and lim.check("ask", "a") is None
    wait = lim.check("ask", "a")                  # 5 a day used up
    assert wait and wait > 3600, wait


def test_ai_quota():
    clock = Clock()
    lim = ratelimit.Limiter({"ai": [(2, 86400)], "ai_total": [(3, 86400)]}, clock=clock)
    assert lim.ai_allowed("a")
    lim.charge_ai("a"); lim.charge_ai("a")
    assert not lim.ai_allowed("a") and lim.ai_allowed("b")
    lim.charge_ai("b")
    assert not lim.ai_allowed("c")                # the total cap covers everyone
    clock.t += 86401
    assert lim.ai_allowed("a")


def _season_df(rows):
    df = pd.DataFrame(rows, columns=["game_id", "player_id", "player_name", "season_id", "game_date",
                                     "pts", "reb", "fg3m", "fg3a"])
    for c in gamelogs.GAME_COLS:
        if c not in df.columns:
            df[c] = 0
    return df[gamelogs.GAME_COLS]


def test_bulk_games_and_career_totals():
    from engine import fetch
    conn = sqlite3.connect(":memory:")
    gamelogs._ensure_tables(conn)
    conn.execute(fetch.CREATE_REFRESH_LOG)
    gamelogs.store_season(conn, "2023-24", _season_df([
        ("1", 7, "A", "22023", "Jan 01, 2024", 30, 5, 2, 4),
        ("2", 7, "A", "22023", "Jan 03, 2024", 20, 7, 1, 6),
        ("1", 8, "B", "22023", "Jan 01, 2024", 10, 12, 0, 0)]))
    gamelogs.store_season(conn, "2024-25", _season_df([
        ("3", 7, "A", "22024", "Jan 02, 2025", 40, 3, 4, 8)]))
    assert gamelogs.loaded(conn)
    gamelogs.rebuild_career_totals(conn)
    a = pd.read_sql("SELECT * FROM career_totals WHERE player_id = 7", conn).iloc[0]
    assert (a["gp"], a["pts"], a["reb"], a["fg3m"], a["fg3a"]) == (3, 90, 15, 7, 18), a
    assert round(a["fg3_pct"], 3) == round(7 / 18, 3)
    # reloading a season replaces it rather than doubling it
    gamelogs.store_season(conn, "2024-25", _season_df([
        ("3", 7, "A", "22024", "Jan 02, 2025", 40, 3, 4, 8)]))
    assert conn.execute("SELECT COUNT(*) FROM games WHERE player_id = 7").fetchone()[0] == 3
    # every player in the logs counts as fetched, so no per-player calls
    assert fetch._last_refresh(conn, "full:8") is not None


if __name__ == "__main__":
    failed = 0
    for test in (test_per_minute_and_day, test_ai_quota, test_bulk_games_and_career_totals):
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {test.__name__}: {e!r}")
    sys.exit(1 if failed else 0)
