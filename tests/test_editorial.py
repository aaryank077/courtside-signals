"""What the private desk (courtside-desk) publishes: read without anyone waiting, kept
when it can't be, and shown as the desk's preview said. tests/fixtures/published.json is
made by that repository's own tests, so the two stay in step.

    venv/bin/python tests/test_editorial.py
"""

import base64
import gzip
import io
import json
import os
import re
import sqlite3
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from http.server import ThreadingHTTPServer
from pathlib import Path

os.environ["COURTSIDE_OFFLINE"] = "1"
for name in ("COURTSIDE_EDITORIAL_TOKEN", "COURTSIDE_DESK_REPO", "DESK_API_KEY"):
    os.environ.pop(name, None)
TMP = tempfile.TemporaryDirectory()
os.environ["COURTSIDE_DESK_FILE"] = str(Path(TMP.name) / "desk.json")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import desk as D, editorial as E, look, scheduled as S  # noqa: E402

HERE = Path(__file__).resolve().parent / "fixtures"
FILE = json.loads((HERE / "published.json").read_text(encoding="utf-8"))
NOON = datetime(2026, 12, 29, 12, tzinfo=S.EASTERN)
PAGE = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
SHAPE = E._shape(FILE)


def _hub(file, sha="1"):
    def opener(req, timeout=None):
        assert req.get_method() == "GET" and req.get_header("Authorization") == "Bearer t"
        return io.BytesIO(json.dumps({"sha": sha, "content": base64.b64encode(json.dumps(file).encode()).decode()}).encode())
    return opener


def _down(req, timeout=None):
    raise urllib.error.URLError("down")


def test_the_last_copy_stays():
    r = E.Reader("a/b", "t", _hub(FILE))
    assert r.shape is None
    r.refresh()
    good = r.shape
    assert good["published_at"] == FILE["published_at"]
    for bad in (_down, _hub({**FILE, "format": 2}, "2"), _hub([], "3")):
        r.open, r.at = bad, 0.0
        assert r.get() is good, "nobody waits"
        for _ in range(100):
            if r.checking.acquire(blocking=False):
                r.checking.release()
                break
            time.sleep(0.01)
        assert r.get() is good


def test_it_looks_at_most_once_a_minute():
    asked = []

    def opener(req, timeout=None):
        asked.append(1)
        return _hub(FILE)(req)
    r = E.Reader("a/b", "t", opener)
    for _ in range(50):
        r.get()
    time.sleep(0.1)
    assert len(asked) == 1
    assert E.Reader("", "", _down).get() is None, "not set up: it never asks"


def test_notes_questions_and_the_ranking():
    out = D.public(SHAPE, NOON)
    assert [q["q"] for q in out["questions"]][0] == "Rockets vs Lakers key stats" and out["published_at"]
    assert [n["title"] for n in out["notes"]] == ["", "What the arrows mean"], "the scheduled one waits for its time"
    later = D.public(SHAPE, datetime(2027, 1, 4, 1, tzinfo=S.EASTERN))
    assert [q["q"] for q in later["questions"]] == ["DPOY race"] and later["notes"][0]["title"] == "Happy New Year"
    teams = [["SAS", 58, 1, "28-6", "x"], ["DEN", 54, 2, "18-12", "y"]]
    power = {"teams": [{"team": "SAS", "rank": 1}, {"team": "DEN", "rank": 2}], "weeks": [{"monday": "2026-12-28", "teams": teams}]}
    shown = D.apply(power, SHAPE)
    assert shown["teams"] == power["teams"] and shown["weeks"][0]["teams"] == teams and "DEN" in shown["weeks"][0]["editor"]["notes"]


def test_stories():
    folder, S.FOLDER = S.FOLDER, Path(tempfile.mkdtemp())
    S._cache["stamp"] = None
    try:
        (S.FOLDER / "celtics-streak.md").write_text("---\ntitle: File\npublish: 2026-12-28\nask: MVP race\n---\nText", encoding="utf-8")
        (S.FOLDER / "january-games.md").write_text("---\ntitle: Older copy\npublish: 2026-12-28\nask: MVP race\ndate: 2026-12-28\n---\nText", encoding="utf-8")
        own = [{"id": "christmas"}, {"id": "no_three"}, {"id": "expansion"}]
        got = S.merge(own, NOON, SHAPE)
        assert [f["id"] for f in got] == ["expansion", "hornets-8-2", "january-games", "christmas"], "featured, the desk's, a file's, the site's; the hidden and the taken down are gone"
        assert got[1]["article"]["date"] == "2026-12-29" and got[1]["article"]["blocks"][2]["type"] == "table" and got[1]["subjects"] == ["CHA"]
        assert got[2]["title"] == "Older copy" and got[2]["article"]["date"] == "2026-12-28", "the desk's version isn't up yet, so the file's stays"
        assert next(f for f in S.merge(own, datetime(2027, 1, 3, tzinfo=S.EASTERN), SHAPE) if f["id"] == "january-games")["title"] == "Five games to circle in January"
        assert [f["id"] for f in S.merge(own, NOON, {})] == ["celtics-streak", "january-games", "christmas", "no_three", "expansion"], "nothing published: as before"
    finally:
        S.FOLDER, S._cache["stamp"] = folder, None


def test_headlines():
    s = lambda title, q: {"short_title": title, "question": q, "source_url": "", "outlet": "ESPN"}
    pin, fix, hide = FILE["headlines"]["pinned"][0]["title"], FILE["headlines"]["fixed"][0], FILE["headlines"]["hidden"][0]["title"]
    feed = [s("Other", "a?"), s(hide, "b?"), s(fix["title"], fix["was"]), s(pin, "Its own question")]
    before = json.dumps(feed)
    out = E.headlines(feed, SHAPE["headlines"], NOON)
    assert [(x["short_title"], x["question"]) for x in out] == [(pin, "Its own question"), ("Other", "a?"), (fix["title"], fix["now"])] and json.dumps(feed) == before
    assert E.headlines(feed[:1], SHAPE["headlines"], NOON)[0]["question"] == FILE["headlines"]["pinned"][0]["questions"][0], "the feed dropped it; the pin keeps it"
    assert [x["short_title"] for x in E.headlines(feed, SHAPE["headlines"], datetime(2027, 1, 2, tzinfo=S.EASTERN))][0] == "Other", "a pin comes off by itself"
    assert E.headlines(feed, {}) is feed


def test_the_look_is_the_desks():
    assert look.css(SHAPE["site"]) + "\n" == (HERE / "look.css").read_text(encoding="utf-8")


def test_every_text_is_on_the_page_as_the_desk_knows_it():
    found = {m[2]: m[3] for m in re.finditer(r'<(\w+)[^>]*? data-edit="(\w+)"[^>]*>(.*?)</\1>', PAGE, re.S)}
    assert set(found) == set(look.TEXTS)
    for id, inner in found.items():
        if id != "headlines_title":                 # the page fills that one in, unless the desk did
            words = re.sub(r"\s+", " ", re.sub(r"</?em>", "*", inner)).strip()
            assert words == look.TEXTS[id][2], (id, words)
    assert set(re.findall(r'data-home="(\w+)"', PAGE)) == set(look.SECTIONS)


def test_the_page_with_new_words_and_order():
    assert E.page(PAGE, None) is PAGE
    out = E.page(PAGE, SHAPE["site"])
    assert 'Ask the <em>numbers.</em></h1>' in out and "Good &lt;b&gt;reads&lt;/b&gt;" in out and "<title>Courtside &amp; Co</title>" in out
    assert re.findall(r'data-home="(\w+)"', out) == [s["id"] for s in SHAPE["site"]["sections"]]
    assert re.search(r'<section data-off [^>]*data-home="games"', out) and out.count('id="result"') == 1 and out.index('id="result"') > out.index('data-home="games"')
    assert "family=Playfair+Display" in out and "family=Inter" in out
    script = lambda t: t[t.index("<script>"):]
    assert script(out) == script(PAGE) and out.count("<section") == PAGE.count("<section"), "nothing else moved"


def test_a_bad_choice_leaves_the_site_as_it_was():
    assert E._shape({**FILE, "site": {"look": {"accent": "red;}</style><script>"}}})["site"] is None
    one = E._shape({**FILE, "stories": [{"id": "x"}, FILE["stories"][0]]})
    assert len(one["stories"]) == 1, "one bad story doesn't take the others down"


def test_over_http():
    import server
    from engine import desk_room
    s = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()

    def ask(path, body=None, **headers):
        req = urllib.request.Request(f"http://127.0.0.1:{s.server_port}{path}", data=json.dumps(body).encode() if body is not None else None, headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()
    key = "k" * 24
    good, real = {"Authorization": f"Bearer {key}"}, server.ask_hybrid
    server.ask_hybrid = lambda q: 1 / 0             # an AI model is never asked
    kept, E.READER.shape = E.READER.shape, None
    context, server._context = server._context, lambda: None
    try:
        assert ask("/api/internal/check", {"q": "MVP race"}, **good)[0] == 404, "no key set up, no endpoint"
        os.environ["DESK_API_KEY"] = key
        assert ask("/api/internal/check", {"q": "MVP race"})[0] == 404 and ask("/api/internal/check", {"q": "MVP race"}, Authorization="Bearer nope")[0] == 404
        assert ask("/api/internal/other", {"q": "x"}, **good)[0] == 404
        got = json.loads(ask("/api/internal/check", {"q": "what is the meaning of life"}, **good)[1])
        assert got["ok"] is False and "can't answer" in got["error"]
        server.MEMO.put("MVP race", {"category": "award_race", "source": "rules", "answer": "Jokic leads."})
        assert json.loads(ask("/api/internal/check", {"q": "MVP race"}, **good)[1]) == {"ok": True, "q": "MVP race", "answer": "Jokic leads."}
        got = json.loads(ask("/api/internal/questions", {"text": "The Spurs won again. What are the Spurs good at?"}, **good)[1])
        assert "SAS" in got["teams"] and "What are the Spurs good at?" in got["questions"] and all(map(desk_room.answerable, got["questions"]))
        plain = ask("/")[1]
        E.READER.shape = SHAPE
        assert "Ask the <em>numbers.</em>" in ask("/")[1] and "published_at" in ask("/api/editorial")[1]
        seen = "".join(ask(p)[1] for p in ("/", "/api/editorial"))
        assert "Zebra" not in seen, "a draft's words never get here"
        E.READER.shape = None
        assert ask("/")[1] == plain, "without the desk, the page is as it was"
    finally:
        os.environ.pop("DESK_API_KEY", None)
        server.ask_hybrid, E.READER.shape, server._context = real, kept, context
        s.shutdown()


def test_the_nightly_bundle_has_nothing_of_the_editors():
    from engine import desk_bundle as B, desk_room as R, next_questions, refresh
    team = {"team": "SAS", "name": "San Antonio Spurs", "rank": 1, "tier": 1, "strength": 58.0, "record": "28-6", "was": 1, "change": 0.1, "why": [], "games": []}
    kept = R.rankings, R.matchups, R.suggestions, next_questions.context, refresh.data_through
    seen = {}
    R.rankings = lambda c: {"monday": "2026-12-28", "before": "2026-12-21", "tiers": ["a"], "teams": [team], "ahead": None, "explained": True, "draft": {"intro": "Zebra"}, "live": {"intro": "Zebra"}, "at": "x"}
    R.matchups, next_questions.context, refresh.data_through = (lambda c, days: [{"id": "1"}]), (lambda c, p: {}), lambda c: "2026-12-28"
    R.suggestions = lambda c, week, context, signals, doc=None: seen.update(doc=doc) or [{"q": "MVP race", "why": "", "from": "Games"}]
    try:
        out = B.write(Path(TMP.name) / "b.json.gz", B.build(sqlite3.connect(":memory:"), {"projections": {"power": {}}}))
        got = json.loads(gzip.decompress(out.read_bytes()))
    finally:
        R.rankings, R.matchups, R.suggestions, next_questions.context, refresh.data_through = kept
    assert "Zebra" not in json.dumps(got) and seen["doc"] == {}, "saved posts and past questions aren't looked at"
    assert set(got) == {"format", "built_at", "data_through", "ranking", "ahead", "games", "suggestions"} and got["ranking"]["teams"][0]["team"] == "SAS" and len(got["suggestions"]) == 2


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
