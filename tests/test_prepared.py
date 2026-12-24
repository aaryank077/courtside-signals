"""Prepared answers, the in-memory copy of recent ones, and the previews on show.

    venv/bin/python tests/test_prepared.py
"""

import os
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["COURTSIDE_OFFLINE"] = "1"

import server  # noqa: E402
from engine import dbsync, frames, handlers, memory, prepared  # noqa: E402
from engine.parser import parse, unread_words  # noqa: E402


def _db(**answers):
    path = Path(tempfile.mkdtemp()) / "courtside.db"
    conn = sqlite3.connect(path)
    prepared.store(conn, {prepared.key(q): prepared.pack(b) for q, b in answers.items()})
    conn.commit()
    conn.close()
    return path


def test_same_question_however_typed():
    keys = {prepared.key(q) for q in ("Luka Dončić last 5 games", "luka doncic  last 5 games?", "LUKA DONCIC LAST 5 GAMES")}
    assert len(keys) == 1, keys
    assert prepared.key("Luka last 5 games") != prepared.key("Luka last 10 games")


def test_lookup():
    path = _db(**{"Who leads?": {"answer": "Dončić", "rows": [[1, None]]}})
    assert prepared.lookup(path, "who leads") == {"answer": "Dončić", "rows": [[1, None]]}
    assert prepared.lookup(path, "who else") is None
    assert prepared.lookup(path.parent / "none.db", "who leads") is None
    empty = path.parent / "old.db"
    sqlite3.connect(empty).close()                  # published before answers were prepared
    assert prepared.lookup(empty, "who leads") is None


def test_every_page_example_is_found_and_read_in_full():
    examples = prepared.page_examples()
    html = (ROOT / "web" / "index.html").read_text()
    assert len(examples) >= 12 and all(e in html for e in examples), examples
    for q in examples + [t.format(p="Stephen Curry") for t in prepared.PER_PLAYER]:
        category, _ = parse(q)
        assert category != "unknown" and not unread_words(q, category), q


def test_questions_have_no_repeats():
    got = prepared.questions([{"ask": "LeBron career high"}, {}], [{"questions": ["lebron career high?", "X last 5 games"]}],
                             [{"question": "Y injury history"}], ["Y"])
    assert len({prepared.key(q) for q in got}) == len(got)
    assert "X last 5 games" in got and got.count("Y injury history") == 1


def test_build_skips_failures():
    def answer(q):
        if q == "bad":
            raise ValueError(q)
        return {"category": "unknown" if q == "huh" else "x", "answer": q}
    assert list(prepared.build(["ok", "bad", "huh"], answer, say=lambda *_: None)) == ["ok"]


def test_memo():
    memo = prepared.Memo(max_bytes=400, ttl=60)
    memo.put("Q", {"a": 1})
    assert memo.get("q?") == {"a": 1}
    old = memo.version
    memo.clear()
    memo.put("Q", {"a": 1}, version=old)            # worked out from data since replaced
    assert memo.get("Q") is None
    for i in range(50):
        memo.put(f"question {i}", {"a": os.urandom(20).hex()})
    assert memo.bytes <= 400 and memo.get("question 49") and memo.get("question 0") is None
    memo.items[prepared.key("question 49")] = (time.time() - 61, b"")
    assert memo.get("question 49") is None


def test_server_uses_the_prepared_answer_then_remembers():
    calls = []
    before = handlers.DB_PATH, dbsync.URL, server.answer_json
    body = {"source": "rules", "category": "x", "params": {}, "answer": "prepared"}
    try:
        handlers.DB_PATH, dbsync.URL = _db(**{"Ready one": body}), "http://x"
        server.answer_json = lambda q, v=None: calls.append(q) or {**body, "answer": "worked out"}
        server.MEMO.clear()
        got = server.answer("READY one?")
        assert got["answer"] == "prepared" and got["question"] == "READY one?" and not calls
        assert server.answer("other")["answer"] == server.answer("Other?")["answer"] == "worked out"
        assert calls == ["other"]
        server.answer_json = lambda q, v=None: calls.append(q) or {**body, "category": "unknown"}
        server.answer("huh"), server.answer("huh")
        assert calls == ["other", "huh", "huh"]     # a question it can't read isn't kept
    finally:
        handlers.DB_PATH, dbsync.URL, server.answer_json = before
        server.MEMO.clear()


def test_previews_shown_are_today_and_tomorrow_eastern():
    games = [{"id": d, "start_utc": d} for d in
             ("2026-12-25T01:00:00Z", "2026-12-25T17:00:00Z", "2026-12-26T03:30:00Z", "2026-12-27T00:00:00Z",
              "2026-12-27T17:00:00Z")]
    from datetime import datetime, timezone
    noon_christmas = datetime(2026, 12, 25, 17, tzinfo=timezone.utc).timestamp()
    assert [g["id"][:13] for g in server._soon(games, noon_christmas)] == \
        ["2026-12-25T17", "2026-12-26T03", "2026-12-27T00"]
    assert server._soon(None) == []


def test_read_table_matches_a_single_read():
    import pandas as pd
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE t (name TEXT, blk REAL, n INTEGER)")
    conn.executemany("INSERT INTO t VALUES (?, ?, ?)",
                     [(f"p{i}", None if i < 7 else i / 2, i) for i in range(20)])
    pd.testing.assert_frame_equal(frames.read_table(conn, "t", rows=5), pd.read_sql("SELECT * FROM t", conn))
    conn.execute("DELETE FROM t")
    assert list(frames.read_table(conn, "t")) == ["name", "blk", "n"]


def test_memory_is_released_only_past_the_limit():
    before = memory.LIMIT_MB, memory.used_mb
    try:
        frames._CACHE["x"] = (1, "table")
        memory.LIMIT_MB, memory.used_mb = 0, lambda: 9999
        assert not memory.trim() and frames._CACHE       # no limit set: a home computer
        memory.LIMIT_MB, memory.used_mb = 512, lambda: 100
        assert not memory.trim() and frames._CACHE
        memory.used_mb = lambda: 400
        assert memory.trim() and not frames._CACHE
    finally:
        memory.LIMIT_MB, memory.used_mb = before
        frames.clear()


if __name__ == "__main__":
    import traceback
    failed = 0
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            try:
                test()
                print(f"PASS {name}")
            except Exception:
                failed += 1
                print(f"FAIL {name}")
                traceback.print_exc()
    sys.exit(1 if failed else 0)
