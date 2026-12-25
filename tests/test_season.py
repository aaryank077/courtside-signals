"""Season wins and award rankings, on made-up seasons. Offline.

    venv/bin/python tests/test_season.py
"""

import os
import re
import sys
from pathlib import Path

os.environ["COURTSIDE_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from engine import award_race as A, season_wins as W  # noqa: E402

FIT = {"noise": 12.0, "home": 2.5, "carry": 0.6, "spread": 3.5}


def _log(team, results, margin=10):
    return [{"team_id": team, "game_id": f"{team}{i}", "wl": r, "plus_minus": margin if r == "W" else -margin} for i, r in enumerate(results)]


def test_ratings_lean_on_last_season_early():
    few, many = pd.DataFrame(_log(1, "WWW")), pd.DataFrame(_log(1, "W" * 60))
    last = {1: 0.0}
    assert 0 < W.rate(few, last, FIT)[1][0] < 4 < W.rate(many, last, FIT)[1][0] < 10
    assert W.rate(few, last, FIT)[1][1] > W.rate(many, last, FIT)[1][1]          # surer with more games


def test_wins_add_up():
    so_far = pd.DataFrame(_log(1, "WWW") + _log(2, "LLL"))
    out = W.simulate(so_far, [(1, 2), (2, 1)], {1: (8.0, 1.0), 2: (-8.0, 1.0)}, FIT, sims=2000)
    assert (out[1] + out[2] == 3 + 2).all()                 # each game left has one winner
    assert out[1].mean() > 4.4 and out[1].min() >= 3
    assert (W.simulate(so_far, [], {1: (8, 1), 2: (-8, 1)}, FIT, sims=10)[1] == 3).all()       # nothing left to play


def test_words_not_percentages():
    assert W.word(0.99) == "Almost certain" and W.word(0.5) == "Could go either way" and W.word(0.0) == "Out of reach"
    assert not any("%" in w for _, w in W.WORDS)


def test_learns_what_winners_share():
    rng, rows, winners = np.random.default_rng(1), [], {}
    for y in range(1990, 2020):
        x = rng.normal(size=(20, 2))
        winners[y] = int(x[:, 0].argmax())                  # voters only care about the first number
        rows += [{"y": y, "player_id": i, "a": v[0], "b": v[1], "part": 1.0, "mpg": 30.0} for i, v in enumerate(x)]
    q = A.candidates(pd.DataFrame(rows), ["a", "b"])
    w = A.learn(q, winners, ["a", "b"])
    assert w[0] > 1 and abs(w[1]) < w[0] / 4, w
    last = A._rank(q[q["y"] == 2019], w, ["a", "b"])
    assert last["player_id"].iloc[0] == winners[2019]


def test_nothing_on_the_page_is_odds():
    """The award page and the win table never carry a chance."""
    source = (ROOT / "engine" / "award_race.py").read_text() + (ROOT / "engine" / "season_wins.py").read_text()
    assert not re.search(r":\.\d%\}", source), "a percentage is formatted for display"
    page = (ROOT / "web" / "index.html").read_text()
    for name in ("renderAwards", "renderWins"):
        body = page[page.index(f"function {name}("):].split("\nfunction ")[0].split("\nasync function ")[0]
        assert "%" not in body, name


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
