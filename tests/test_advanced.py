"""Advanced stats: the Basketball-Reference import (engine/advanced.py) and
playoff PER (engine/playoff_stats.py), on small synthetic data.

    venv/bin/python tests/test_advanced.py
"""

import os
import sys
from pathlib import Path

import pandas as pd

os.environ["COURTSIDE_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import advanced as A  # noqa: E402
from engine import playoff_stats as P  # noqa: E402


def _adv_rows():
    base = {"lg": "NBA", "age": 25, "pos": "SF", "gs": 0, "ts_percent": 0.6, "usg_percent": 25,
            "ows": 5, "dws": 3, "ws_48": 0.2, "obpm": 3, "dbpm": 1, "bpm": 4, "vorp": 3}
    rows = [
        {**base, "season": 2024, "player": "Traded Guy", "player_id": "tg01", "team": "2TM", "g": 70, "mp": 2000, "per": 18, "ws": 8},
        {**base, "season": 2024, "player": "Traded Guy", "player_id": "tg01", "team": "BOS", "g": 30, "mp": 900, "per": 17, "ws": 3},
        {**base, "season": 2024, "player": "Traded Guy", "player_id": "tg01", "team": "LAL", "g": 40, "mp": 1100, "per": 19, "ws": 5},
        {**base, "season": 2024, "player": "Nikola Jokić", "player_id": "jokicni01", "team": "DEN", "g": 79, "mp": 2700, "per": 31, "ws": 17},
        {**base, "season": 2024, "player": "Bench Guy", "player_id": "bg01", "team": "DEN", "g": 82, "mp": 400, "per": 40, "ws": 1},
        {**base, "season": 1972, "lg": "ABA", "player": "ABA Guy", "player_id": "ab01", "team": "VIR", "g": 80, "mp": 3000, "per": 25, "ws": 10},
    ]
    return pd.DataFrame(rows)


def test_import():
    df = A.parse(_adv_rows())
    assert set(df["league"]) == {"NBA"}                       # ABA dropped
    traded = df[df["bref_id"] == "tg01"]
    assert len(traded) == 1 and traded.iloc[0]["team"] == "2TM"   # combined row only
    assert set(df["season"]) == {"2023-24"}                   # season named by its start
    assert df[df["bref_id"] == "jokicni01"].iloc[0]["key"] == "nikola jokic"
    q = A.qualified(df)
    assert "bg01" not in set(q["bref_id"])                    # 400 minutes doesn't rank
    assert {"tg01", "jokicni01"} <= set(q["bref_id"])


def _playoff_games():
    """Two teams, two games each way, 1990: a star and a role player per team."""
    rows = []
    for gid, date in (("1", "1990-05-01"), ("2", "1990-05-03")):
        for team, opp, star_pts in (("AAA", "BBB", 40), ("BBB", "AAA", 20)):
            for pid, name, mins, pts in ((1 if team == "AAA" else 3, f"Star {team}", 40, star_pts),
                                         (2 if team == "AAA" else 4, f"Role {team}", 200, 60)):
                rows.append({"game_id": gid + team, "player_id": pid, "player_name": name,
                             "season_id": "41989", "game_date": date, "matchup": f"{team} vs. {opp}",
                             "wl": "W" if team == "AAA" else "L", "min": mins,
                             "fgm": pts // 2.5, "fga": pts // 2, "fg3m": 1, "fg3a": 3,
                             "ftm": 4, "fta": 5, "oreb": 2, "dreb": 6, "reb": 8, "ast": 5,
                             "stl": 1, "blk": 1, "tov": 3, "pf": 3, "pts": pts})
    df = pd.DataFrame(rows)
    df["season"] = "1989-90"
    df["team"] = df["matchup"].str[:3]
    df["opp"] = df["matchup"].str[-3:]
    return df


def test_playoff_per():
    c = P.campaigns(_playoff_games())
    assert len(c) == 4
    # minutes-weighted average PER is 15 by construction
    avg = (c["per"] * c["min"]).sum() / c["min"].sum()
    assert abs(avg - 15) < 1e-6, avg
    star_a = c[c["player_name"] == "Star AAA"].iloc[0]
    star_b = c[c["player_name"] == "Star BBB"].iloc[0]
    assert star_a["per"] > star_b["per"]
    assert star_a["deep_run"] and star_a["finals"]


def test_primes_pieces():
    """Best primes: seasons are labeled like ours, and numbers count against
    each season's own qualified players (a 30-point scorer in a low-scoring
    year stands out more than in a high-scoring one)."""
    import pandas as pd
    from engine import primes
    assert primes._label(1991) == "1990-91" and primes._label(2000) == "1999-00"
    df = pd.DataFrame({"season": [1960] * 4 + [2020] * 4,
                       "pts": [10, 12, 14, 30, 20, 24, 28, 30]})
    z = primes._z(df, "pts", pd.Series([True] * 8))
    assert z[3] > z[7] > 0, z.tolist()     # 30 in 1960 is further above its league than 30 in 2020
    assert [e[0] for e in primes.ERAS][0] == "All eras"


if __name__ == "__main__":
    failed = 0
    for test in (test_import, test_playoff_per, test_primes_pieces):
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {test.__name__}: {e!r}")
    sys.exit(1 if failed else 0)
