"""Head coaches: Wikipedia table parsing, lining stints up with games, coach stats, parsing."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine import coach_stats as S  # noqa: E402
from engine import coaches as C  # noqa: E402
from engine import parser as P  # noqa: E402
from engine.wikitables import tables  # noqa: E402

PAGE = """
<table class="wikitable">
<tr><th rowspan="2">#</th><th rowspan="2">Name</th><th rowspan="2">Term</th>
    <th colspan="3">Regular season</th><th colspan="2">Playoffs</th></tr>
<tr><th>GC</th><th>W</th><th>L</th><th>W</th><th>L</th></tr>
<tr><td colspan="8">Kansas City Kings</td></tr>
<tr><td>1</td><td>P. J. Smith<sup>[a]</sup></td><td>1990&ndash;1992</td><td>10</td><td>6</td><td>4</td><td>0</td><td>0</td></tr>
<tr><td>2</td><td>Ann Jones*</td><td>1992&ndash;present</td><td>12</td><td>5</td><td>7</td><td rowspan="2">1</td><td>2</td></tr>
<tr><td></td><td>Totals</td><td></td><td>22</td><td>11</td><td>11</td><td>2</td></tr>
</table>
"""


def test_tables_and_stints():
    t = tables(PAGE)[0]
    assert t[0]["header"] and t[1]["header"]
    assert t[1]["cells"][:3] == ["#", "Name", "Term"], "rowspan headers carry down"
    assert t[-1]["cells"][6] == "1", "rowspan data cells carry down"
    st = C.parse_stints(PAGE)
    assert [s["coach"] for s in st] == ["P.J. Smith", "Ann Jones"], st
    assert st[0] == {"coach": "P.J. Smith", "term": "1990–1992", "games": 10, "wins": 6, "losses": 4}
    assert C.term_window("1990–1992") == ("1989-07-01", "1993-06-30")
    assert C.term_window("1992–present")[1] is None


def _games(wins, start="1990-11-01"):
    d = pd.date_range(start, periods=len(wins), freq="2D").strftime("%Y-%m-%d")
    return pd.DataFrame({"game_date": d, "win": wins})


def test_align():
    rng = np.random.default_rng(0)
    wins = rng.integers(0, 2, 30)
    g = _games(wins)
    stints = [{"coach": "A", "term": "1990–1992", "games": 10, "wins": int(wins[:10].sum()), "losses": None},
              {"coach": "B", "term": "1990–1992", "games": 8, "wins": 99, "losses": None},    # no exact match
              {"coach": "C", "term": "1991–present", "games": 6, "wins": int(wins[18:24].sum()), "losses": None}]
    out = C.align(stints, g)
    assert out[0]["matched"] and (out[0]["start"], out[0]["end"]) == (0, 10)
    assert not out[1]["matched"] and (out[1]["start"], out[1]["end"]) == (10, out[2]["start"])
    assert out[2]["matched"] and out[2]["end"] == 30, "the current coach gets games after his page record"


def _cg():
    """Two teams, two seasons; team 1 fires its coach 20 games into season two."""
    rows = []
    for season in ("2020-21", "2021-22"):
        for team_id, team in ((1, "AAA"), (2, "BBB")):
            for k in range(50):
                if team_id == 1:
                    coach = "Old" if season == "2020-21" or k < 20 else "New"
                    win = int(k % 3 == 0) if coach == "Old" else int(k % 2 == 0)
                else:
                    coach = "Steady"
                    win = int(k % 3 != 0)
                rows.append({"season": season, "game_id": f"{season}{k}", "game_date": str((pd.Timestamp(f"{season[:4]}-11-01") + pd.Timedelta(days=k)).date()),
                             "team_id": team_id, "team": team, "coach": coach, "win": win,
                             "plus_minus": 5.0 if win else -5.0, "confirmed": True})
    return pd.DataFrame(rows)


def test_coach_stats():
    cg = _cg()
    car = S.careers(cg)
    assert car.iloc[0]["coach"] == "Steady" and car.iloc[0]["games"] == 100
    h = S.head_to_head(cg, "Old", "Steady")
    assert h["games"] == 70 and h["a_wins"] + h["b_wins"] == 70
    ch, sm = S.firings(cg, band=1.0)
    assert len(ch) == 1 and ch.iloc[0]["out"] == "Old" and ch.iloc[0]["in"] == "New"
    assert ch.iloc[0]["after"] > ch.iloc[0]["before"]


def test_parse():
    P._coach_names = lambda: ({"gregg popovich": "Gregg Popovich", "phil jackson": "Phil Jackson",
                               "steve kerr": "Steve Kerr"},
                              {"popovich": "Gregg Popovich", "jackson": "Phil Jackson", "kerr": "Steve Kerr"})
    cases = {
        "Who is the winningest coach in NBA history?": {"kind": "leaders", "sort": "wins"},
        "What is Gregg Popovich's record?": {"kind": "record", "coach": "Gregg Popovich"},
        "Steve Kerr coaching record": {"kind": "record", "coach": "Steve Kerr"},
        "Phil Jackson vs Popovich as coaches": {"kind": "head_to_head",
                                                "coaches": ["Phil Jackson", "Gregg Popovich"]},
        "Do mid-season coach firings work?": {"kind": "firing"},
        "Which coaches had the biggest impact on new teams?": {"kind": "effect"},
        "Longest tenured coach with the Jazz": {"kind": "tenure", "team": "UTA"},
        "best winning percentage among active coaches": {"kind": "leaders", "sort": "pct", "active": True},
    }
    for q, want in cases.items():
        got = P.parse(q)
        assert got == ("coach", want), (q, got)
        assert P.unread_words(q, "coach") == [], (q, P.unread_words(q, "coach"))
    # a player-coach without the word "coach" is still a player question
    assert P.parse("How many points did Steve Kerr score?")[0] != "coach"


if __name__ == "__main__":
    failed = 0
    for test in (test_tables_and_stints, test_align, test_coach_stats, test_parse):
        try:
            test()
            print(f"PASS {test.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {test.__name__}\n{e}")
    sys.exit(1 if failed else 0)
