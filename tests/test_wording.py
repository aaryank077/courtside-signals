"""How answers read, on every question the frozen snapshot can answer: a short
headline with just the stat, the context kept apart, no numbers in parentheses,
and "this season" instead of the current season's label.

    venv/bin/python tests/test_wording.py
"""

import json
import os
import re
import sys
import tempfile
from pathlib import Path

os.environ["COURTSIDE_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import shutil  # noqa: E402

import pandas as pd  # noqa: E402

from engine import handlers  # noqa: E402
from engine.parser import ask, parse  # noqa: E402
from engine.vocab import CURRENT_SEASON  # noqa: E402

MAX_HEADLINE = 140
NUMBER_IN_PARENS = re.compile(r"\([^)]*\d[^)]*\)")

EXPECTED = {
    "Curry's 2015-16 points per game": "Stephen Curry averaged 30.1 PPG in 2015-16.",
    "Steph Curry's best 3-point shooting season with at least 400 attempts":
        "Stephen Curry's best season by 3P% was 2015-16, at 45.4%.",
    "Career-high Steph Curry":
        "Stephen Curry's most points in a game is 62, vs the Trail Blazers on Jan 3, 2021.",
    "Who has the most All-NBA selections?": "LeBron James has the most All-NBA selections: 21.",
    "Who leads in assists last season?": "League leaders are only loaded for this season, not 2025-26.",
}


def _snapshot():
    tmp = Path(tempfile.mkdtemp())
    shutil.copy(ROOT / "evals" / "snapshot.db", tmp / "t.db")
    handlers.DB_PATH, handlers._FAILED_PATH = tmp / "t.db", tmp / "failed.jsonl"


def test_plain_season():
    plain = handlers.plain_season
    assert plain(f"He leads in {CURRENT_SEASON} so far.") == "He leads this season."
    assert plain(f"The {CURRENT_SEASON} Lakers are 9-1.") == "This season's Lakers are 9-1."
    assert plain(f"2019-20 to {CURRENT_SEASON}") == "2019-20 to this season"
    assert plain("In 2015-16 he shot 45.4%.") == "In 2015-16 he shot 45.4%."
    assert plain("") == "" and plain(None) is None


def test_expected_answers():
    _snapshot()
    for question, expected in EXPECTED.items():
        assert ask(question)["answer"] == expected, (question, ask(question)["answer"])


def test_every_answer_is_short_and_plain():
    from test_parser import PARSE_CASES
    _snapshot()
    questions = [q for q, _, _ in PARSE_CASES]
    for name in ("questions", "holdout"):
        with open(ROOT / "evals" / f"{name}.jsonl", encoding="utf-8") as f:
            questions += [json.loads(line)["question"] for line in f if line.strip()]
    answered, bad = 0, []
    for q in dict.fromkeys(questions):
        if parse(q)[0] == "team_matchup":      # needs the schedule, which the snapshot doesn't have
            continue
        try:
            r = ask(q)
        except pd.errors.DatabaseError as e:     # so are team results, coaches and a few others
            assert "no such table" in str(e), (q, e)
            continue
        if r.get("error"):
            continue
        answered += 1
        head, more = r["answer"], r["analysis"]
        for problem, hit in (("long headline", len(head) > MAX_HEADLINE),
                             ("more than one sentence", re.search(r"(?<!vs)(?<!Jr)\. [A-Z]", head)),
                             ("number in parentheses", NUMBER_IN_PARENS.search(f"{head} {more}")),
                             ("season label", CURRENT_SEASON in f"{head} {more}")):
            if hit:
                bad.append(f"{problem}: {q!r} -> {head!r} / {more!r}")
    assert not bad, "\n".join(bad)
    assert answered >= 150, f"only {answered} questions were answered"


if __name__ == "__main__":
    failed = 0
    for test in (test_plain_season, test_expected_answers, test_every_answer_is_short_and_plain):
        try:
            test()
            print(f"PASS {test.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {test.__name__}\n{e}")
    sys.exit(1 if failed else 0)
