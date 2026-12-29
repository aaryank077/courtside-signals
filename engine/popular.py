"""The most-asked questions, for the search box's rotating placeholder.

Answered questions are counted in the `asked_questions` table (keyed by the
question lowercased with spaces collapsed), in a small database of its own next
to courtside.db, so replacing the stats doesn't erase it. A visitor counts once per question
per day, so one person repeating a question can't push it up; visitors are only
held in memory, never stored. Until enough people have asked, the list is
topped up with SEED, hand-picked questions that show the range.
"""

import os
import re
import sqlite3
import threading
from datetime import date
from pathlib import Path

MAX_LEN = 70          # longer questions don't fit the search box
MIN_ASKS = 2          # a question needs this many visitor-days to count as popular

SEED = [
    "How many 30-point games does Luka have against the Lakers?",
    "MVP race",
    "Power rankings",
    "Who leads the league in assists?",
    "Will the Spurs win 60 games?",
    "How rare is a 46-point, 15-rebound game?",
    "Will anyone beat Curry's 3-point record?",
    "Wemby vs Wilt at the same age",
    "Jokic's longest streak of triple-doubles",
    "Most technical fouls this season",
    "Where does Julius Randle shoot best?",
    "How has Wembanyama played lately?",
    "Are superstars older now than earlier?",
    "What's Luka's record when he scores 40+?",
    "LeBron career high",
]

_seen = set()                 # (visitor, key) counted today
_day = [None]
_lock = threading.Lock()


def connect(stats_db):
    """The site's own database: COURTSIDE_SITE_DB, or site.db beside the stats.
    Counts an older version kept in the stats database are copied over once."""
    path = Path(os.environ.get("COURTSIDE_SITE_DB") or Path(stats_db).parent / "site.db")
    new = not path.exists()
    conn = sqlite3.connect(path, timeout=10)
    _ensure(conn)
    if new:
        try:
            old = sqlite3.connect(f"file:{stats_db}?mode=ro", uri=True)
            rows = old.execute("SELECT key, question, asks, last_asked FROM asked_questions").fetchall()
            old.close()
            conn.executemany("INSERT OR IGNORE INTO asked_questions VALUES (?, ?, ?, ?)", rows)
        except sqlite3.Error:
            pass   # nothing to bring over
        conn.commit()
    return conn


def _key(question):
    return re.sub(r"\s+", " ", question.strip().lower()).rstrip("?. ")


def _ensure(conn):
    conn.execute("CREATE TABLE IF NOT EXISTS asked_questions (key TEXT PRIMARY KEY, "
                 "question TEXT, asks INTEGER, last_asked TEXT)")


def record(conn, question, visitor=None):
    """Count an answered question (once per visitor per day). Never raises:
    a busy database just skips the count."""
    question = re.sub(r"\s+", " ", question.strip())
    if not question or len(question) > MAX_LEN:
        return
    key, today = _key(question), date.today().isoformat()
    with _lock:
        if _day[0] != today or len(_seen) > 50_000:
            _seen.clear()       # a new day (or a flood): start the dedupe over
            _day[0] = today
        if visitor is not None:
            if (visitor, key) in _seen:
                return
            _seen.add((visitor, key))
    try:
        _ensure(conn)
        conn.execute("INSERT INTO asked_questions VALUES (?, ?, 1, ?) "
                     "ON CONFLICT(key) DO UPDATE SET asks = asks + 1, "
                     "question = excluded.question, last_asked = excluded.last_asked",
                     (key, question, today))
        conn.commit()
    except sqlite3.Error:
        pass


def popular(conn, n=12):
    """Up to n questions: the most asked first, then SEED to fill."""
    rows = []
    try:
        _ensure(conn)
        rows = conn.execute("SELECT question FROM asked_questions WHERE asks >= ? "
                            "ORDER BY asks DESC, last_asked DESC LIMIT ?",
                            (MIN_ASKS, n)).fetchall()
    except sqlite3.Error:
        pass
    out, keys = [], set()
    for q in [r[0] for r in rows] + SEED:
        if _key(q) not in keys:
            keys.add(_key(q))
            out.append(q[0].upper() + q[1:])
        if len(out) == n:
            break
    return out


def asked(conn, n=12):
    """The questions visitors really asked most, without SEED."""
    try:
        _ensure(conn)
        return [r[0] for r in conn.execute("SELECT question FROM asked_questions WHERE asks >= ? ORDER BY asks DESC, last_asked DESC LIMIT ?", (MIN_ASKS, n))]
    except sqlite3.Error:
        return []
