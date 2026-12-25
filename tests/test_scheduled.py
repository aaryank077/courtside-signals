"""Stories written ahead: when they show, what's read, and that a mistake in
one can't take the others down.

    venv/bin/python tests/test_scheduled.py
"""

import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path

os.environ["COURTSIDE_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import scheduled as S  # noqa: E402

STORY = """---
title: The rematch
publish: 2026-12-25 09:00
until: 2026-12-27
ask: Who leads the league in assists?
teams: SAS, NYK
---

The Knicks won **four** of five ([NBA.com](https://www.nba.com/a_(b))).

## By the numbers

| Totals | Knicks | Spurs |
|---|---|---|
| Points | 522 | 510 |

- One
- Two: with a colon
"""


def _folder(**files):
    S.FOLDER = Path(tempfile.mkdtemp())
    S._cache["stamp"] = None
    for name, text in files.items():
        (S.FOLDER / f"{name}.md").write_text(text, encoding="utf-8")


def _at(text):
    return datetime.fromisoformat(text)


OWN = [{"id": "stars"}, {"id": "expansion"}]
ids = lambda now: [f["id"] for f in S.merge(OWN, _at(now))]


def test_shows_only_in_its_time():
    _folder(rematch=STORY)
    # times are Eastern whatever the server's clock is set to
    assert ids("2026-12-25T13:59:00+00:00") == ["stars", "expansion"]
    assert ids("2026-12-25T14:00:00+00:00") == ["rematch", "stars", "expansion"]
    assert ids("2026-12-27T04:59:00+00:00")[0] == "rematch"
    assert ids("2026-12-27T05:00:00+00:00") == ["stars", "expansion"]


def test_reads_the_story():
    _folder(rematch=STORY)
    f = S.read(S.FOLDER / "rematch.md")["finding"]
    assert f["subjects"] == ["SAS", "NYK"] and f["title"] == "The rematch"
    assert [b["type"] for b in f["article"]["blocks"]] == ["p", "h", "table", "list"], f["article"]["blocks"]
    assert f["article"]["blocks"][2] == {"type": "table", "head": ["Totals", "Knicks", "Spurs"], "rows": [["Points", "522", "510"]]}
    assert f["article"]["blocks"][3]["items"] == ["One", "Two: with a colon"]


def test_schedules_the_sites_own():
    _folder(vegas="---\nstory: expansion\npublish: 2027-01-05\nuntil: 2027-01-20\n---\n")
    assert ids("2027-01-04T12:00:00-05:00") == ["stars"]                  # held back until its time
    assert ids("2027-01-06T12:00:00-05:00") == ["expansion", "stars"]


def test_defaults_and_order():
    _folder(old=STORY.replace("until: 2026-12-27\n", ""), new=STORY.replace("12-25 09:00", "12-26 09:00").replace(
        "until: 2026-12-27", "until: never"), _draft="not a story", README="notes")
    assert ids("2026-12-26T12:00:00-05:00")[:2] == ["new", "old"]          # newest first
    assert ids("2027-01-02T12:00:00-05:00")[0] == "new" and "old" not in ids("2027-01-02T12:00:00-05:00")


def test_mistakes_are_named_and_skipped():
    for wrong, says in ((STORY.replace("2026-12-25 09:00", "Christmas"), "can't read the time"),
                        (STORY.replace("title:", "titel:"), "unknown setting"),
                        (STORY + "- \n", "bullet is empty"),
                        (STORY.replace("until: 2026-12-27", "until: 2026-12-01"), "before publish"),
                        (STORY.replace("| 522 | 510 |", "| 522 |"), "number of columns"),
                        ("no settings", "between two ---")):
        _folder(good=STORY, bad=wrong)
        try:
            S.read(S.FOLDER / "bad.md")
        except S.StoryError as e:
            assert says in str(e), (says, e)
        else:
            raise AssertionError(says)
        assert ids("2026-12-25T12:00:00-05:00") == ["good", "stars", "expansion"]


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
