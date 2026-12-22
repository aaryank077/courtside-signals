"""Technical fouls, flagrants and ejections: ESPN payload parsing and the
discipline handler, on a synthetic payload in a temporary database.

    venv/bin/python tests/test_discipline.py
"""

import os
import sqlite3
import sys
import tempfile
from pathlib import Path

os.environ["COURTSIDE_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import discipline as D  # noqa: E402
from engine import handlers  # noqa: E402

NAMES = ["gamesPlayed", "avgMinutes", "avgFouls", "flagrantFouls", "technicalFouls",
         "ejections", "doubleDouble", "tripleDouble", "minutes", "rebounds", "fouls",
         "avgRebounds"]


def _athlete(name, team, gp, tech, flagrant, ejections):
    totals = [str(gp), "30.0", "3.0", str(flagrant), str(tech), str(ejections),
              "0", "0", "700", "100", "75", "4.0"]
    return {"athlete": {"displayName": name, "teamShortName": team},
            "categories": [{"name": "general", "totals": totals}]}


PAYLOAD = {"categories": [{"name": "general", "names": NAMES}],
           "athletes": [_athlete("Dillon Brooks", "PHX", 25, 12, 2, 2),
                        _athlete("Draymond Green", "GS", 20, 4, 1, 1),
                        _athlete("Luka Doncic", "LAL", 22, 4, 0, 0),
                        _athlete("Stephen Curry", "GS", 24, 0, 0, 0)]}


def _db():
    path = Path(tempfile.mkdtemp()) / "t.db"
    with sqlite3.connect(path) as conn:
        D.parse(PAYLOAD).to_sql("discipline", conn, index=False)
    handlers.DB_PATH = path


def test_parse():
    df = D.parse(PAYLOAD, season="2026-27")
    assert list(df["tech"]) == [12, 4, 4, 0]
    assert df.iloc[0]["flagrant"] == 2 and df.iloc[0]["ejections"] == 2
    assert df.iloc[0]["gp"] == 25 and (df["season"] == "2026-27").all()
    assert D.espn_season("2026-27") == 2027


def test_leaders_and_ties():
    _db()
    r = handlers.follow_query("discipline", {"stat": "tech"})
    assert r["answer"].startswith("Dillon Brooks leads the league with 12 technical fouls")
    assert "3 players have at least one" in r["analysis"]
    assert list(r["table"]["rank"][:3]) == [1, 2, 2]


def test_player_and_team():
    _db()
    r = handlers.discipline({"stat": "tech", "player": "Luka Doncic"})
    assert "4 technical fouls" in r["answer"] and "tied for 2nd" in r["answer"]
    r = handlers.discipline({"stat": "tech", "player": "Dillon Brooks"})
    assert "the most in the league" in r["answer"]
    r = handlers.discipline({"stat": "ejections", "team": "GSW"})
    assert r["answer"].startswith("Draymond Green leads the Warriors with 1 ejection ")


if __name__ == "__main__":
    failed = 0
    for test in (test_parse, test_leaders_and_ties, test_player_and_team):
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {test.__name__}: {e!r}")
    sys.exit(1 if failed else 0)
