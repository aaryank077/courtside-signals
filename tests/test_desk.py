"""The editor's desk: who gets in, that nothing saved is lost, and that readers
see what was published and nothing else.

    venv/bin/python tests/test_desk.py
"""

import base64
import io
import json
import os
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from datetime import datetime
from http.server import ThreadingHTTPServer
from pathlib import Path

os.environ["COURTSIDE_OFFLINE"] = "1"
os.environ["COURTSIDE_DESK_PASSWORD"] = "right"
TMP = tempfile.TemporaryDirectory()
os.environ["COURTSIDE_DESK_FILE"] = str(Path(TMP.name) / "desk.json")
os.environ.pop("COURTSIDE_DESK_REPO", None)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from engine import desk as D, desk_room as R, desk_store as K, playoff_model as M, power_words as W, scheduled as S  # noqa: E402

TUESDAY = datetime(2026, 12, 29, 12, tzinfo=S.EASTERN)


def _power():
    row = lambda t, s, tier: [t, s, tier, "20-10", "Because."]
    now = [row("SAS", 58, 1), row("BOS", 56, 1), row("LAL", 54, 2), row("DEN", 53, 2), row("MIN", 52, 3)]
    return {"teams": [{"team": r[0], "rank": i, "strength": r[1], "tier": r[2], "was": i} for i, r in enumerate(now, 1)],
            "weeks": [{"monday": "2026-12-28", "tiers": ["a", "b", "c"], "teams": now}, {"monday": "2026-12-21", "tiers": ["a", "b", "c"], "teams": now}]}


def _raises(fn, words):
    try:
        fn()
    except K.DeskError as e:
        assert words in str(e), str(e)
    else:
        raise AssertionError(f"should have said: {words}")


def test_a_move_keeps_the_models_place_in_sight():
    doc = {"rankings": {"2026-12-28": {"live": {"intro": "Hello.", "moves": [{"team": "MIN", "to": 2, "why": "Healthy."}], "notes": {"LAL": "Watch them."}}}}}
    before = _power()
    out = D.apply(before, doc)
    assert [t["team"] for t in out["teams"]] == ["SAS", "MIN", "BOS", "LAL", "DEN"] == [r[0] for r in out["weeks"][0]["teams"]]
    moved = out["teams"][1]
    assert (moved["rank"], moved["model_rank"], moved["was"], moved["tier"], moved["strength"]) == (2, 5, 5, 1, 52), "its own strength, the tier it lands in"
    assert out["weeks"][0]["editor"]["moves"] == {"MIN": {"model": 5, "why": "Healthy."}} and out["weeks"][0]["editor"]["notes"] == {"LAL": "Watch them."}
    assert "editor" not in out["weeks"][1] and before == _power(), "other weeks, and the model's own copy, are left alone"


def test_a_draft_changes_nothing():
    p = _power()
    assert D.apply(p, {"rankings": {"2026-12-28": {"draft": {"intro": "x", "moves": [], "notes": {}}, "live": None}}}) is p
    assert D.apply(p, {}) is p and D.apply(None, {}) is None


def test_tiers_never_go_backwards():
    model, tier = list("ABCDEF"), dict(zip("ABCDEF", [1, 1, 2, 2, 3, 3]))
    for moves in ([("F", 1)], [("A", 6)], [("F", 2), ("A", 4)], [("C", 2), ("B", 5)]):
        moves = [{"team": t, "to": n} for t, n in moves]
        got = D.tiers_after(model, tier, moves)
        ranked = D.order(model, moves)
        assert all(ranked[m["to"] - 1] == m["team"] for m in moves), "each lands where it was put"
        assert [got[t] for t in ranked] == sorted(got[t] for t in ranked)


def test_what_cant_be_published():
    move = {"moves": [{"team": "MIN", "to": 2, "why": ""}]}
    assert D.clean_rankings(move, False)["moves"], "a draft may wait for its reason"
    _raises(lambda: D.clean_rankings(move, True), "Say why the Timberwolves moved")
    _raises(lambda: D.clean_rankings({"moves": [{"team": "MIN", "to": 2, "why": "a"}, {"team": "DEN", "to": 2, "why": "b"}]}, True), "clash")
    _raises(lambda: D.clean_rankings({"moves": [{"team": "XXX", "to": 2}]}, False), "needs a team")
    _raises(lambda: D.clean_questions([{"q": f"question {i}"} for i in range(D.QUESTIONS + 1)]), "fits")
    _raises(lambda: D.clean_note({"text": "x", "teams": ["Spurs"]}), "three-letter")
    _raises(lambda: D.clean_note({"text": "x", "starts": "2027-01-02T09:00", "ends": "2027-01-01T09:00"}), "end before")


def test_readers_see_only_whats_up():
    note = lambda id, **more: {"id": id, "title": "", "text": "Hi **there**", "where": "home", "teams": [], "starts": "2026-12-28T09:00:00-05:00", "ends": None, "status": "published", **more}
    doc = {"questions": {"2026-12-28": {"live": [{"q": "MVP race", "why": ""}]}, "2027-01-04": {"live": [{"q": "DPOY race", "why": ""}]}},
           "notes": [note("up"), note("draft", status="draft"), note("later", starts="2026-12-30T09:00:00-05:00"), note("over", ends="2026-12-29T09:00:00-05:00")], "posts": [{"id": "p", "text": "private"}]}
    out = D.public(doc, TUESDAY)
    assert [n["id"] for n in out["notes"]] == ["up"] and [q["q"] for q in out["questions"]] == ["MVP race"]
    assert "private" not in json.dumps(out)
    assert [q["q"] for q in D.public(doc, datetime(2027, 1, 4, 1, tzinfo=S.EASTERN))["questions"]] == ["DPOY race"], "next week's go up by themselves"


class FakeGitHub:
    """The contents API: one file, and a save with an old version is refused."""
    def __init__(self):
        self.doc, self.sha, self.steal = None, 0, None

    def __call__(self, req, timeout=None):
        fail = lambda code: urllib.error.HTTPError(req.full_url, code, "no", {}, io.BytesIO(b"{}"))
        if req.get_method() == "GET":
            if self.doc is None:
                raise fail(404)
            return io.BytesIO(json.dumps({"sha": str(self.sha), "content": base64.b64encode(self.doc).decode()}).encode())
        body = json.loads(req.data)
        if self.steal:                      # another server saves first
            self.doc, self.sha, self.steal = self.steal, self.sha + 1, None
        if body.get("sha") != (str(self.sha) if self.doc is not None else None):
            raise fail(409)
        self.doc, self.sha = base64.b64decode(body["content"]), self.sha + 1
        return io.BytesIO(json.dumps({"content": {"sha": str(self.sha)}}).encode())


def test_two_servers_saving_lose_nothing():
    hub = FakeGitHub()
    s = K.Store(K.GitHubFile("a/b", "t", hub))
    s.change(lambda d: d.update(a=1), "one")
    hub.steal = json.dumps({"a": 1, "b": 2}).encode()
    s.change(lambda d: d.update(c=3), "two")
    assert json.loads(hub.doc) == {"a": 1, "b": 2, "c": 3} == s.doc


def test_a_failed_save_changes_nothing():
    hub = FakeGitHub()
    s = K.Store(K.GitHubFile("a/b", "t", hub))
    s.change(lambda d: d.update(a=1), "one")

    def down(req, timeout=None):
        raise urllib.error.URLError("down")
    s.place.open = down
    _raises(lambda: s.change(lambda d: d.update(a=2), "two"), "Nothing was changed")
    assert s.doc == {"a": 1}


def test_losing_access_keeps_what_readers_see():
    hub = FakeGitHub()
    s = K.Store(K.GitHubFile("a/b", "t", hub))
    s.change(lambda d: d.update(a=1), "one")

    def gone(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
    s.place.open = gone
    _raises(lambda: s.change(lambda d: d.update(a=2), "two"), "Nothing was changed")
    assert s.doc == {"a": 1}


def test_another_servers_moves_are_noticed():
    hub, told = FakeGitHub(), []
    here, there = (K.Store(K.GitHubFile("a/b", "t", hub)) for _ in range(2))
    here.change(lambda d: d.update(rankings={}), "one")
    here.moved = lambda: told.append(1)
    there.change(lambda d: d.update(notes=[]), "a note")
    here.refresh()
    assert not told, "a note doesn't change any answer"
    there.change(lambda d: d.update(rankings={"2026-12-28": {}}), "a move")
    here.refresh()
    assert told == [1]


def test_signing_in():
    token = K.sign_in("right", now=1000)
    assert K.sign_in("wrong") is None and token
    assert K.signed_in(token, now=2000) and not K.signed_in(token, now=1000 + 86400 * K.SESSION_DAYS + 1)
    until, rest = token.split(".", 1)
    assert not K.signed_in(f"{int(until) + 999}.{rest}", now=2000) and not K.signed_in("", now=2000) and not K.signed_in("a.b.é", now=2000)
    os.environ["COURTSIDE_DESK_PASSWORD"] = "new"
    try:
        assert not K.signed_in(token, now=2000), "a new password signs everyone out"
        os.environ["COURTSIDE_DESK_PASSWORD"] = ""
        assert not K.signed_in(token, now=2000) and K.sign_in("") is None, "no password, no desk"
    finally:
        os.environ["COURTSIDE_DESK_PASSWORD"] = "right"


def test_over_http():
    import server
    s = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{s.server_port}"

    def ask(path, body=None, cookie="", **headers):
        kind = {"Content-Type": "application/json"} if body is not None else {}
        req = urllib.request.Request(base + path, data=json.dumps(body).encode() if body is not None else None, headers={**kind, "Cookie": cookie, **headers})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, r.read(), r.headers
        except urllib.error.HTTPError as e:
            return e.code, e.read(), e.headers
    try:
        assert ask("/api/desk/home")[0] == 401 and ask("/api/desk/notes", {"text": "x", "publish": True})[0] == 401
        assert ask("/api/desk/login", {"password": "wrong"})[0] == 401
        status, _, headers = ask("/api/desk/login", {"password": "right"})
        made = headers["Set-Cookie"]
        cookie = made.split(";")[0]
        assert status == 200 and "HttpOnly" in made and "SameSite=Strict" in made
        assert ask("/api/desk/notes", {"text": "Up now", "publish": True}, cookie, Origin="https://elsewhere.example")[0] == 403
        assert ask("/api/desk/notes", {"text": "Up now", "publish": True}, cookie, **{"Content-Type": "text/plain"})[0] == 415
        assert ask("/api/desk/notes", {"text": "Up now", "publish": True}, cookie)[0] == 200
        assert ask("/api/desk/notes", {"text": "Not yet", "publish": False}, cookie)[0] == 200
        seen = ask("/api/editorial")[1].decode()
        assert "Up now" in seen and "Not yet" not in seen
        assert ask("/api/ask", {"q": "x"})[0] == 404, "nothing else takes a POST"
        os.environ["COURTSIDE_DESK_PASSWORD"] = ""
        assert ask("/desk")[0] == 404 and ask("/api/desk/home", cookie=cookie)[0] == 404
        os.environ["COURTSIDE_DESK_PASSWORD"] = "right"
        codes = [ask("/api/desk/login", {"password": "guess"})[0] for _ in range(8)]
        assert codes[-1] == 429, "guessing is cut off"
    finally:
        os.environ["COURTSIDE_DESK_PASSWORD"] = "right"
        s.shutdown()


def test_links_are_rebuilt_not_followed():
    assert R.find("see https://twitter.com/NBA/status/123?s=20")[:2] == ("X", "https://x.com/NBA/status/123")
    assert R.find("https://old.reddit.com/r/nba/comments/abc12/some_title/?utm=1")[1] == "https://www.reddit.com/r/nba/comments/abc12/"
    assert R.find("https://www.reddit.com/r/nba/comments/abc12/some_title/k9z/")[1] == "https://www.reddit.com/r/nba/comments/abc12/_/k9z/"
    for bad in ("http://169.254.169.254/latest", "https://x.com.evil.com/a/status/1", "https://evil.com/?https://notreddit.com/r/nba", "file:///etc/passwd"):
        assert R.find(bad) is None, bad


def test_posts_become_questions():
    said = {"html": '<blockquote><p lang="en">Wembanyama had 8 blocks &amp; the Spurs won <a href="https://t.co/x">https://t.co/x</a></p>&mdash; Someone</blockquote>', "author_name": "Someone"}
    asked = []

    def web(req, timeout=None):
        asked.append(req.full_url)
        return io.BytesIO(json.dumps(said).encode())
    got = R.add_posts("https://x.com/a/status/1\nhttps://example.com/x", opener=web)
    post = got["added"][0]
    assert post["text"] == "Wembanyama had 8 blocks & the Spurs won" and post["author"] == "Someone" and post["questions"]
    assert all(R.answerable(q) for q in post["questions"]) and len(got["unread"]) == 1 and len(asked) == 1
    assert R.add_posts("https://x.com/a/status/1", opener=web)["added"] == [], "the same post isn't added twice"

    def refuse(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 403, "no", {}, None)
    got = R.add_posts("https://www.reddit.com/r/nba/comments/zz9/t/", opener=refuse)
    assert not got["added"] and "Paste the post's text" in got["unread"][0]["why"]
    got = R.add_posts("https://www.reddit.com/r/nba/comments/zz9/t/\nTimberwolves without Anthony Edwards", opener=refuse)
    assert got["added"][0]["url"] and got["added"][0]["site"] == "Reddit"


def test_causes_add_up_to_the_score():
    rng = np.random.default_rng(1)
    cols = sorted(set(M.RESULTS + M.SPREAD))
    t = pd.DataFrame(rng.normal(size=(30, len(cols))), columns=cols).assign(team=[f"T{i}" for i in range(30)], loss=[2.0] + [0.0] * 29)
    m = {"results": rng.normal(size=len(M.RESULTS)), "quality": rng.normal(size=len(M.SPREAD)), "mean": np.zeros(len(M.SPREAD)), "sd": np.ones(len(M.SPREAD)),
         "center": np.zeros(2), "scale": np.array([1.5, 2.0]), "gap": 0.8, "home": 0.0}
    got, score = W.causes(t, m, 10), M.score(M.without(t), m)
    score = np.asarray(score) - np.mean(score)
    for i, team in enumerate(t["team"]):
        assert set(got[team]) == set(W.CAUSES)
        assert abs(sum(got[team].values()) - 10 * score[i]) < 0.1, team


def test_only_real_changes_are_named():
    a, b = ({"causes": {k: v for k in W.CAUSES}} for v in (1.0, 1.0))
    b["causes"] = {**b["causes"], "record": 0.2, "margin": 2.5, "form": 1.1}
    assert R.why(a, b) == [{"cause": "Scoring margin", "points": 1.5}, {"cause": "Record", "points": -0.8}]
    assert R.why({}, b) == [], "nothing to compare with"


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
