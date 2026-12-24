"""Answers worked out ahead of time, so a small server only looks them up.

The stats change once a day, so the daily job (update.py) answers everything
clickable on the home page, in the game previews and in today's headlines, plus
PER_PLAYER for everyone who has played this season: headline cards written
later in the day mostly reuse those. They travel in the published database
(table prepared_answers). Anything else a visitor asks is kept in memory
(Memo) until the data changes.

A question matches however it's capitalized or accented: "Luka Dončić last 5
games" and "luka doncic last 5 games?" are the same key.
"""

import json
import re
import sqlite3
import threading
import time
import zlib
from collections import OrderedDict
from pathlib import Path

TABLE = "prepared_answers"
CREATE = f"CREATE TABLE IF NOT EXISTS {TABLE} (key TEXT PRIMARY KEY, body BLOB)"

# the questions headline cards ask about a player (engine/headlines.py)
PER_PLAYER = ["{p} injury history", "{p} stats this season", "{p} last 5 games",
              "{p} last 10 games", "{p} career high in points", "{p} usage and turnovers"]


def key(question):
    from engine.parser import normalize
    return re.sub(r"\s+", " ", normalize(question)).strip(" ?.!")


def pack(body):
    return zlib.compress(json.dumps(body, ensure_ascii=False, default=str, separators=(",", ":")).encode(), 6)


def unpack(blob):
    return json.loads(zlib.decompress(blob))


# ---------------------------------------------------------------- what to prepare

def page_examples(html=None):
    """The example questions written into the page (EXAMPLES in web/index.html)."""
    if html is None:
        html = (Path(__file__).resolve().parent.parent / "web" / "index.html").read_text()
    block = re.search(r"const EXAMPLES = \[(.*?)\n\];", html, re.S)
    out = []
    for items in re.findall(r"items: \[(.*?)\]", block.group(1) if block else "", re.S):
        out += json.loads(f"[{items}]")
    return out


def questions(findings=(), previews=(), signals=(), players=()):
    """Every question to prepare, the clickable ones first, without repeats."""
    from engine import popular
    out = page_examples() + list(popular.SEED)
    out += [f.get("ask") for f in findings or ()]
    out += [q for g in previews or () for q in g.get("questions") or ()]
    out += [s.get("question") for s in signals or ()]
    out += [t.format(p=p) for p in players for t in PER_PLAYER]
    seen = {}
    for q in out:
        if q:
            seen.setdefault(key(q), q)
    return list(seen.values())


def build(wanted, answer, say=print):
    """{key: packed answer}. One that fails or isn't understood is left out:
    the server answers it the usual way."""
    out, failed, started = {}, 0, time.time()
    for q in wanted:
        try:
            body = answer(q)
        except Exception as e:
            failed += 1
            say(f"  couldn't prepare {q!r}: {e!r}")
            continue
        if body.get("category") != "unknown":
            out[key(q)] = pack(body)
    say(f"Prepared {len(out)} of {len(wanted)} answers in {time.time() - started:.0f}s "
        f"({sum(map(len, out.values())) / 1e6:.1f} MB); {failed} failed.")
    return out


def store(conn, answers):
    conn.execute(f"DROP TABLE IF EXISTS {TABLE}")    # yesterday's are out of date
    conn.execute(CREATE)
    conn.executemany(f"INSERT INTO {TABLE} VALUES (?, ?)", list((answers or {}).items()))


# ---------------------------------------------------------------- looking up

def lookup(db_path, question):
    """The prepared answer, or None."""
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5)
    except sqlite3.Error:
        return None
    try:
        row = conn.execute(f"SELECT body FROM {TABLE} WHERE key = ?", (key(question),)).fetchone()
        return unpack(row[0]) if row else None
    except (sqlite3.Error, zlib.error, ValueError):
        return None
    finally:
        conn.close()


class Memo:
    """Answers given since the data last changed, compressed, the least
    recently used dropped first. `ttl`: an answer can mention today's date."""

    def __init__(self, max_bytes=8_000_000, ttl=6 * 3600):
        self.max_bytes, self.ttl = max_bytes, ttl
        self.items, self.bytes, self.version = OrderedDict(), 0, 0
        self.lock = threading.Lock()

    def get(self, question):
        k = key(question)
        with self.lock:
            hit = self.items.get(k)
            if hit is None:
                return None
            if time.time() - hit[0] > self.ttl:
                self._drop(k)
                return None
            self.items.move_to_end(k)
        return unpack(hit[1])

    def put(self, question, body, version=None):
        """`version`: self.version from before the answer was worked out; an
        answer from data that has since been replaced isn't kept."""
        k, blob = key(question), pack(body)
        with self.lock:
            if version is not None and version != self.version:
                return
            self._drop(k)
            self.items[k] = (time.time(), blob)
            self.bytes += len(blob)
            while self.bytes > self.max_bytes:
                self._drop(next(iter(self.items)))

    def _drop(self, k):
        old = self.items.pop(k, None)
        if old:
            self.bytes -= len(old[1])

    def clear(self):
        with self.lock:
            self.items.clear()
            self.bytes = 0
            self.version += 1
