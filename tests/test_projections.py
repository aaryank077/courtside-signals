"""Projection models: tail math, the team-season simulation, rare-event fits, parsing."""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine import rare_events as R  # noqa: E402
from engine import team_seasons as T  # noqa: E402
from engine.parser import parse, unread_words  # noqa: E402


def test_normal_tail():
    for x in (-9, -4, -1, 0, 1, 4):
        exact = 0.5 * math.erfc(-x / math.sqrt(2))
        got = float(np.exp(T._log_norm_cdf(x)))
        assert abs(got - exact) <= 1e-6 * max(exact, 1e-300) + 1e-12, (x, got, exact)


def test_team_simulation():
    cal = {"home_edge": 2.5, "noise": 12.3, "spread": 4.6}
    base = T.simulate(cal, n_seasons=2000, seed=1, chunk=1000)
    wide = T.simulate({**cal, "spread": 6.5}, n_seasons=2000, seed=1, chunk=1000)
    assert 0 < base["p_perfect"] < 1e-3, base["p_perfect"]
    assert wide["p_perfect"] > base["p_perfect"], "a less balanced league makes 82-0 likelier"
    assert wide["max_wins"].mean() > base["max_wins"].mean()
    assert abs(base["wins_hist"] @ np.arange(83) - 41) < 0.5, "average team wins 41"
    assert T.years_to(0.5) == 1 and math.isinf(T.years_to(0))


def test_rare_event_fit():
    rng = np.random.default_rng(3)
    seasons = [f"{y}-{str(y + 1)[-2:]}" for y in range(2000, 2010)]
    # power-law performances above 50 with alpha 8, 30 a season
    vals, seas = [], []
    for s in seasons:
        x = 50 * (1 - rng.random(30)) ** (-1 / 8)
        vals += list(x)
        seas += [s] * 30
    r = R.project(vals, seas, seasons, 50, 100)
    assert r["kind"] == "power" and 6 < r["alpha"] < 10, r["alpha"]
    assert abs(r["rate"] - 30) < 1e-9
    assert r["years"] < r["years_other"], "an exponential tail is thinner than a power law"


def test_parse():
    cases = {
        "How likely is a team to go 82-0?": "team_perfect",
        "When will a team beat 73-9?": "team_wins74",
        "Will a team ever win 74 games?": "team_wins74",
        "How likely is a team to go 0-82?": "team_winless",
        "Will a team ever finish worse than 9-73?": "team_worst",
        "Will anyone score 100 points in a game again?": "game100",
        "Will anyone average 50 points a game again?": "ppg50",
    }
    for q, key in cases.items():
        assert parse(q) == ("projection", {"key": key}), (q, parse(q))
        assert not unread_words(q, "projection"), (q, unread_words(q, "projection"))


if __name__ == "__main__":
    failed = 0
    for test in (test_normal_tail, test_team_simulation, test_rare_event_fit, test_parse):
        try:
            test()
            print(f"PASS {test.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {test.__name__}\n{e}")
    sys.exit(1 if failed else 0)
