"""Stories written ahead of time, shown when their time comes.

Each story is a text file in stories/ (see stories/README.md): a few settings
between --- lines, then the story in simple Markdown. The server reads the
files when it starts and checks the clock on every request, so a story appears
and leaves on time without a deploy or the daily job.

A file with `story: <id>` instead of a title schedules one of the stories the
site writes itself (engine/findings.py): shown first during its time, hidden
outside it.
"""

import re
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

FOLDER = Path(__file__).resolve().parent.parent / "stories"
EASTERN = ZoneInfo("America/New_York")
DAYS = 7                # how long a story stays up without an `until`
SETTINGS = {"title", "publish", "until", "kicker", "summary", "ask", "big", "small", "teams", "date", "story"}
_cache = {"stamp": None, "stories": []}


class StoryError(ValueError):
    pass


def when(text):
    """"2026-12-25 9:00" or "2026-12-25", US Eastern -> an exact time."""
    for form in ("%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(text.strip(), form).replace(tzinfo=EASTERN)
        except ValueError:
            pass
    raise StoryError(f"can't read the time {text!r}: write it like 2026-12-25 09:00 (24-hour, Eastern)")


def blocks(text):
    """Simple Markdown -> the page's blocks: headings, paragraphs, bullet or
    numbered lists and tables. Bold and links are left for the page."""
    out = []
    for part in re.split(r"\n\s*\n", text.strip()):
        lines = [l.rstrip() for l in part.splitlines() if l.strip()]
        para = []

        def flush():
            if para:
                out.append({"type": "p", "text": " ".join(para)})
                para.clear()
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            if re.match(r"#{1,6}\s", line):
                flush()
                out.append({"type": "h", "text": line.lstrip("#").strip()})
            elif line.startswith("|"):
                flush()
                rows = []
                while i < len(lines) and lines[i].strip().startswith("|"):
                    rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                    i += 1
                rows = [r for r in rows if not all(re.fullmatch(r":?-+:?", c) for c in r)]
                if any(len(r) != len(rows[0]) for r in rows):
                    raise StoryError(f"a table row has a different number of columns: {rows[0]}")
                out.append({"type": "table", "head": rows[0], "rows": rows[1:]})
                continue
            elif re.match(r"([-*]|\d+\.)(\s|$)", line):
                flush()
                numbered, items = line[0].isdigit(), []
                while i < len(lines) and re.match(r"([-*]|\d+\.)(\s|$)", lines[i].strip()):
                    items.append(re.sub(r"^([-*]|\d+\.)\s*", "", lines[i].strip()))
                    i += 1
                if "" in items:
                    raise StoryError("a bullet is empty: finish it or delete it")
                out.append({"type": "list", "numbered": numbered, "items": items})
                continue
            else:
                para.append(line)
            i += 1
        flush()
    return out


def read(path):
    """One file -> {id, publish, until, story} or {id, publish, until, finding}."""
    text = Path(path).read_text(encoding="utf-8").replace("\r\n", "\n")
    m = re.match(r"---\n(.*?)\n---\n?(.*)", text, re.S)
    if not m:
        raise StoryError("the file has to start with settings between two --- lines")
    s = {}
    for line in m[1].splitlines():
        if not line.strip() or line.strip().startswith("#"):
            continue
        name, colon, value = line.partition(":")
        name = name.strip().lower()
        if not colon or name not in SETTINGS:
            raise StoryError(f"unknown setting {line.strip()!r}; the ones it knows: {', '.join(sorted(SETTINGS))}")
        s[name] = value.strip().strip('"')
    if not s.get("publish"):
        raise StoryError("there's no publish time")
    start = when(s["publish"])
    end = (None if s.get("until", "").lower() == "never" else when(s["until"]) if s.get("until") else start + timedelta(days=DAYS))
    if end and end <= start:
        raise StoryError("until is before publish")
    out = {"id": Path(path).stem, "publish": start, "until": end}
    if s.get("story"):
        return {**out, "story": s["story"]}
    body = blocks(m[2])
    for need, there in (("title", s.get("title")), ("a story under the settings", body), ("ask", s.get("ask"))):
        if not there:
            raise StoryError(f"there's no {need}")
    if s.get("date"):
        s["date"] = when(s["date"]).date().isoformat()
    return {**out, "finding": finding(out["id"], s, body)}


def finding(id, s, body):
    """A written story in the shape of the ones the site writes itself. s: its settings; body: its blocks."""
    first = next((b["text"] for b in body if b["type"] == "p"), "")
    summary = s.get("summary") or re.sub(r"\*\*|\[([^\]]*)\]\([^)]*\)", r"\1", first)
    return {
        "id": id, "kicker": s.get("kicker") or "Story", "title": s["title"], "headline": summary, "detail": summary,
        "banner": {"big": s.get("big") or s.get("kicker") or "Story", "small": s.get("small") or summary},
        "ask": s["ask"], "chart": None, "image": None,
        "subjects": [t.strip() for t in s.get("teams", "").split(",") if t.strip()],
        "article": {"dek": s.get("summary"), "date": s.get("date") or None, "blocks": body, "method": []}}


def files():
    """Story files, without notes: names starting with _ and the README."""
    return sorted(p for p in FOLDER.glob("*.md") if not p.name.startswith("_") and p.stem.lower() != "readme")


def load():
    """Every readable story. A file with a mistake is reported and skipped, so
    it can't take the page down. Files are read again only when they change."""
    stamp = tuple((p.name, p.stat().st_mtime_ns) for p in files())
    if stamp != _cache["stamp"]:
        out = []
        for p in files():
            try:
                out.append(read(p))
            except (StoryError, OSError, UnicodeError) as e:
                print(f"  [stories] skipped {p.name}: {e}", flush=True)
        _cache.update(stamp=stamp, stories=out)
    return _cache["stories"]


def live(story, now):
    return story["publish"] <= now and (story["until"] is None or now < story["until"])


def merge(findings, now=None, desk=None):
    """The stories to show now: any the editor features, then scheduled ones, newest
    on top, then the site's own. desk: what the private desk published (engine/editorial.py);
    a story of its own takes the place of a file with the same name once it's up."""
    from engine import editorial
    now = now or datetime.now(EASTERN)
    desk = editorial.published() if desk is None else desk
    theirs, choices = desk.get("stories") or [], desk.get("site_stories") or {}
    begun = {s["id"] for s in theirs if s["publish"] <= now}
    findings = list(findings or [])
    own = {f["id"]: f for f in findings}
    first, moved = [], set()
    for s in sorted([*theirs, *(s for s in load() if s["id"] not in begun)], key=lambda s: s["publish"], reverse=True):
        if "story" in s:
            moved.add(s["story"])
            if live(s, now) and s["story"] in own and own[s["story"]] not in first:
                first.append(own[s["story"]])
        elif live(s, now):
            first.append({**s["finding"], "posted": s["publish"].isoformat()})      # the desk orders its preview by it
            moved.add(s["id"])
    hide, feature = set(choices.get("hide") or []), choices.get("feature") or []
    shown = [f for f in first + [f for f in findings if f["id"] not in moved] if f["id"] not in hide]
    return sorted(shown, key=lambda f: feature.index(f["id"]) if f["id"] in feature else len(feature))
