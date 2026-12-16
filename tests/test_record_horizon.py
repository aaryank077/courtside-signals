"""Record-horizon tests: era scaling, the tail fit and the simulation, on
synthetic careers; and parsing of "when will anyone break it?" questions.

    venv/bin/python tests/test_record_horizon.py

Offline: no nba_api calls.
"""

import os
import sys
from pathlib import Path

os.environ["COURTSIDE_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from engine import record_horizon as RH  # noqa: E402
from engine.parser import parse, unread_words  # noqa: E402
from engine.vocab import CURRENT_SEASON  # noqa: E402

NOW = int(CURRENT_SEASON[:4])


def _season(year):
    return f"{year}-{str(year + 1)[-2:]}"


def _league():
    """Assists per team-game: 20 before 2000, 25 since (so older seasons scale by 1.25)."""
    return pd.DataFrame([{"season": _season(y), "team_games": 2460.0,
                          "team_ast": 20.0 if y < 2000 else 25.0} for y in range(1965, NOW + 1)])


def _totals(seed=1):
    """80 players debut a year from 1970; career totals are exponential-ish with
    a long tail, spread evenly over 4-18 seasons."""
    rng = np.random.default_rng(seed)
    rows, pid = [], 0
    for debut in range(1970, NOW + 1):
        for _ in range(80):
            pid += 1
            seasons = int(rng.integers(4, 19))
            total = rng.exponential(1500)
            for k in range(seasons):
                year = debut + k
                if year > NOW:
                    break
                rows.append({"player_id": pid, "player_name": f"P{pid}", "season": _season(year),
                             "ast": total / seasons})
    return pd.DataFrame(rows)


def test_era_factors():
    f = RH.era_factors(_league(), "ast")
    assert abs(f["1990-91"] - 1.25) < 1e-9 and abs(f[_season(NOW - 1)] - 1.0) < 1e-9, f


def test_tail_and_horizon():
    totals, league = _totals(), _league()
    paths = RH.career_paths(totals, "ast", RH.era_factors(league, "ast"))
    finished = [p["cum"][-1] for p in paths.values() if p["debut"] <= NOW - RH.FINISHED_LAG]
    tail = RH.Tail(finished)
    assert tail.p_above(20000) < tail.p_above(10000) < tail.p_above(5000), tail.kind

    easy = RH.horizon(totals, league, "ast", record=6000, sims=200)
    hard = RH.horizon(totals, league, "ast", record=14000, sims=200)
    curve = [c["p_broken"] for c in easy["curve"]]
    assert curve == sorted(curve), "chance of having been broken can't go down"
    assert easy["median_years"] < hard["median_years"], (easy["median_years"], hard["median_years"])
    assert easy["p_by"][2050] >= hard["p_by"][2050]
    assert hard["classes_per_career"] > easy["classes_per_career"]


def test_parse():
    cases = [
        ("How many years until the assists record is broken?", {"stat": "ast", "chase": True, "horizon": True}),
        ("When will someone break the assists record?", {"stat": "ast", "chase": True, "horizon": True}),
        ("Will the rebounding record ever be broken?", {"stat": "reb", "chase": True, "horizon": True}),
        ("What year will the assist record fall?", {"stat": "ast", "chase": True, "horizon": True}),
        ("Will anyone beat Curry's 3-point record?", {"stat": "fg3m", "chase": True, "players": ["Stephen Curry"]}),
        ("What are the odds Wemby beats LeBron's points record?",
         {"stat": "pts", "chase": True, "players": ["Victor Wembanyama", "LeBron James"]}),
    ]
    for question, params in cases:
        got = parse(question)
        assert got == ("all_time", params), (question, got)
        assert not unread_words(question, "all_time"), (question, unread_words(question, "all_time"))


if __name__ == "__main__":
    failed = 0
    for test in (test_era_factors, test_tail_and_horizon, test_parse):
        try:
            test()
            print(f"PASS {test.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {test.__name__}\n{e}")
    sys.exit(1 if failed else 0)
