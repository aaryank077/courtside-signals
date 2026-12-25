"""See what's scheduled, and check the files before publishing them.

    python stories.py            # every story in stories/, when it runs, and any mistakes
    python stories.py --new "Spurs vs. Knicks: the rematch" "2026-12-25 09:00"

Exits with an error if a file has a mistake; the tests run the same check.
How to write one: stories/README.md.
"""

import re
import sys
from datetime import datetime

from engine import scheduled as S

TEMPLATE = """---
title: {title}
publish: {publish}
until: {until}
kicker: This season
summary: One sentence under the title.
big: 4-1
small: What the big number on the card means
ask: Who leads the league in assists?
---

First paragraph.

## A heading

- A bullet, with **bold** or a [link](https://www.nba.com)
"""


def problems(path, story):
    """What a reader would trip over that the file format can't see."""
    from engine import findings
    from engine.parser import parse, unread_words
    if "story" in story:
        source = findings.__file__
        with open(source, encoding="utf-8") as f:
            known = f'"{story["story"]}"' in f.read()
        return [] if known else [f"the site has no story called {story['story']!r}"]
    ask = story["finding"]["ask"]
    category, _ = parse(ask)
    if category in ("unknown", "ambiguous") or unread_words(ask, category):
        return [f"the site can't answer its question: {ask!r}"]
    return []


def main():
    args = sys.argv[1:]
    if args[:1] == ["--new"]:
        if len(args) < 3:
            sys.exit('Write: python stories.py --new "Title" "2026-12-25 09:00"')
        title, publish = args[1], S.when(args[2])
        path = S.FOLDER / (re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:60] + ".md")
        if path.exists():
            sys.exit(f"{path} already exists.")
        until = (publish + S.timedelta(days=S.DAYS)).strftime("%Y-%m-%d %H:%M")
        path.write_text(TEMPLATE.format(title=title, publish=publish.strftime("%Y-%m-%d %H:%M"), until=until), encoding="utf-8")
        print(f"Created {path}. Write the story, then run: python stories.py")
        return
    now, bad = datetime.now(S.EASTERN), 0
    if not S.files():
        print('Nothing scheduled. Start one with: python stories.py --new "Title" "2026-12-25 09:00"')
    show = lambda t: t.strftime("%a %b %-d, %-I:%M %p") if t else "no end"
    for path in S.files():
        try:
            story = S.read(path)
            wrong = problems(path, story)
        except S.StoryError as e:
            story, wrong = None, [str(e)]
        if story:
            state = "LIVE" if S.live(story, now) else "waiting" if story["publish"] > now else "over"
            print(f"{state:8}{show(story['publish'])} to {show(story['until'])} ET  {path.name}")
        for w in wrong:
            bad += 1
            print(f"  MISTAKE in {path.name}: {w}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
