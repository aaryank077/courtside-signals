"""Most-asked questions for the search placeholder: counted once per visitor
per day, topped up with the hand-picked SEED list.

    venv/bin/python tests/test_popular.py
"""

import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import popular  # noqa: E402


def test_counts_and_seed():
    conn = sqlite3.connect(":memory:")
    assert popular.popular(conn, n=3) == popular.SEED[:3]
    # one visitor repeating a question counts once a day
    for _ in range(5):
        popular.record(conn, "who leads the league in steals?", visitor="a")
    assert popular.popular(conn, n=3) == popular.SEED[:3]   # below MIN_ASKS
    popular.record(conn, "Who leads the league in steals", visitor="b")
    top = popular.popular(conn, n=3)
    assert top[0] == "Who leads the league in steals", top
    assert top[1:] == popular.SEED[:2]
    # too long for the box: never counted
    popular.record(conn, "x" * 200, visitor="c")
    assert conn.execute("SELECT COUNT(*) FROM asked_questions").fetchone()[0] == 1


if __name__ == "__main__":
    failed = 0
    for test in (test_counts_and_seed,):
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {test.__name__}: {e!r}")
    sys.exit(1 if failed else 0)
