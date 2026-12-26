"""Publishing the database, and keeping a server's copy current.

One machine updates the database and publishes it as a single compressed file
(update.py --publish). A server given COURTSIDE_DB_URL downloads that file when
it starts, then checks for a newer one every COURTSIDE_DB_CHECK_MINUTES (60)
and swaps it in while running. The server needs no disk of its own: if the
host wipes it, the next start downloads it again.

The home page and Projections results are computed before publishing and travel
in the file (table site_snapshots), with the answers to the questions people
click (engine/prepared.py), so a small server never builds them.

Those results are also published by themselves, in a file of a few megabytes
(HOME_ASSET). A server that has just started loads it first, so the home page
and the common questions work while the full database is still downloading.
"""

import gzip
import json
import os
import shutil
import sqlite3
import threading
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

from engine import prepared

URL = os.environ.get("COURTSIDE_DB_URL") or ""
CHECK_MINUTES = float(os.environ.get("COURTSIDE_DB_CHECK_MINUTES") or 20)
SNAPSHOTS = "site_snapshots"
CREATE_SNAPSHOTS = f"CREATE TABLE IF NOT EXISTS {SNAPSHOTS} (name TEXT PRIMARY KEY, saved_at REAL, body TEXT)"
PRIVATE = ("asked_questions",)          # visitors' questions are never published
KEEP = ("headline_frames",)             # what the server worked out itself (a frame can cost an AI call)

HOME_ASSET = "home.db.gz"

ready = threading.Event()
home = threading.Event()                # the small file is in: the home page can be shown
if not URL:
    ready.set()                         # the database is managed by hand; nothing to wait for


def _games(conn):
    return conn.execute("SELECT COUNT(*) FROM games").fetchone()[0]


# ---------------------------------------------------------------- publishing

def pack(db_path, out, snapshots=None, answers=None):
    """A clean, compressed copy of the database at `out`. SQLite's own backup
    is used, so a server that is writing at the time can't spoil the copy."""
    out = Path(out)
    tmp = out.with_suffix(".tmp.db")
    tmp.unlink(missing_ok=True)
    src, dst = sqlite3.connect(db_path, timeout=60), sqlite3.connect(tmp)
    try:
        src.backup(dst)
        for table in PRIVATE:
            dst.execute(f"DROP TABLE IF EXISTS {table}")
        dst.execute(CREATE_SNAPSHOTS)
        dst.executemany(f"INSERT OR REPLACE INTO {SNAPSHOTS} VALUES (?, ?, ?)",
                        [(name, time.time(), json.dumps(data, ensure_ascii=False, default=str))
                         for name, data in (snapshots or {}).items() if data])
        prepared.store(dst, answers)
        dst.commit()
        dst.execute("PRAGMA journal_mode = DELETE")
        dst.execute("VACUUM")
    finally:
        src.close()
        dst.close()
    part = out.with_suffix(".part")
    with open(tmp, "rb") as f, gzip.open(part, "wb", compresslevel=6) as z:
        shutil.copyfileobj(f, z, 1 << 20)
    part.replace(out)
    tmp.unlink()
    return out


def pack_home(out, snapshots, answers):
    """The home page's results and the prepared answers alone, compressed."""
    out = Path(out)
    tmp = out.with_suffix(".tmp.db")
    tmp.unlink(missing_ok=True)
    conn = sqlite3.connect(tmp)
    conn.execute(CREATE_SNAPSHOTS)
    conn.executemany(f"INSERT INTO {SNAPSHOTS} VALUES (?, ?, ?)",
                     [(name, time.time(), json.dumps(data, ensure_ascii=False, default=str))
                      for name, data in snapshots.items() if data])
    prepared.store(conn, answers)
    conn.commit()
    conn.close()
    with open(tmp, "rb") as f, gzip.open(out, "wb", compresslevel=6) as z:
        shutil.copyfileobj(f, z, 1 << 20)
    tmp.unlink()
    return out


def home_path(db_path):
    return Path(db_path).with_name("home.db")


# ---------------------------------------------------------------- receiving

def download(url, to, etag=None):
    """Download and unpack the published database to `to`. Returns its version
    tag, or None if it's the version we already have."""
    req = urllib.request.Request(url, headers={"User-Agent": "courtside-signals/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        tag = resp.headers.get("ETag") or resp.headers.get("Last-Modified")
        if etag and tag == etag:
            return None                 # closing now skips the body
        # gzip checks the length and checksum, so a cut-off download raises here
        with gzip.GzipFile(fileobj=resp) as z, open(to, "wb") as f:
            shutil.copyfileobj(z, f, 1 << 20)
    return tag or str(time.time())


def install(new, db_path):
    """Swap `new` in as the database. Raises, leaving the old one in place, if
    it isn't a usable copy."""
    new, db_path = Path(new), Path(db_path)
    conn = sqlite3.connect(new)
    try:
        if not _games(conn):
            raise ValueError("the downloaded database has no games")
        old_exists = db_path.exists() and db_path.stat().st_size > 0
        if old_exists:
            conn.execute("ATTACH ? AS old", (str(db_path),))
            for table in KEEP:
                sql = conn.execute("SELECT sql FROM old.sqlite_master WHERE name = ?", (table,)).fetchone()
                try:
                    if not sql:
                        continue
                    if not conn.execute("SELECT 1 FROM main.sqlite_master WHERE name = ?", (table,)).fetchone():
                        conn.execute(sql[0])
                    conn.execute(f"INSERT OR REPLACE INTO main.{table} SELECT * FROM old.{table}")
                except sqlite3.Error as e:      # a changed layout: start that table over
                    print(f"  [database] didn't keep {table}: {e}", flush=True)
            conn.commit()
    finally:
        conn.close()
    if not old_exists:
        new.replace(db_path)
        return
    # hold the write lock while swapping: a half-finished write's journal file
    # would otherwise be applied to the new database and corrupt it
    lock = sqlite3.connect(db_path, timeout=60, isolation_level=None)
    try:
        lock.execute("BEGIN IMMEDIATE")
        new.replace(db_path)
    finally:
        lock.close()


def shipped(db_path):
    """{name: (data, saved_at)} for the results published with the database."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return {n: (json.loads(body), at)
                for n, at, body in conn.execute(f"SELECT name, saved_at, body FROM {SNAPSHOTS}")}
    except sqlite3.Error:
        return {}
    finally:
        conn.close()


def sync(db_path, on_new, url=None):
    """Download and swap in a newer database if there is one. Returns whether
    there was; on_new() runs after a swap, to drop anything remembered."""
    db_path = Path(db_path)
    tag_file = db_path.with_suffix(".etag")
    have = tag_file.read_text() if tag_file.exists() and db_path.exists() else None
    db_path.parent.mkdir(parents=True, exist_ok=True)
    new = db_path.with_suffix(".new")
    try:
        tag = download(url or URL, new, have)
        if tag is None:
            if not ready.is_set():      # restarted with its disk intact
                on_new()
                ready.set()
            return False
        install(new, db_path)
    finally:
        new.unlink(missing_ok=True)
    tag_file.write_text(tag)
    on_new()
    ready.set()
    return True


def load_home(db_path, on_home, url=None):
    """Load the small file, if one is published. Never raises: without it the
    page waits for the full database, as before."""
    path = home_path(db_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        new = path.with_suffix(".new")
        download(url or URL.rsplit("/", 1)[0] + "/" + HOME_ASSET, new)
        new.replace(path)
        on_home()
        home.set()
        print("  [database] home page ready", flush=True)
    except Exception as e:
        print(f"  [database] no home page file: {e}", flush=True)


def start(db_path, on_new, on_home=None):
    """Keep the database current in the background. Until the first copy is
    in, failures are retried every 20 seconds."""
    def loop():
        if on_home:
            load_home(db_path, on_home)
        while True:
            try:
                if sync(db_path, on_new):
                    print("  [database] new version in place", flush=True)
            except (urllib.error.URLError, OSError, EOFError, ValueError, sqlite3.Error) as e:
                print(f"  [database] couldn't update: {e}", flush=True)
                if not ready.is_set() and Path(db_path).exists() and Path(db_path).stat().st_size:
                    try:
                        on_new()            # an older copy on disk beats none
                        ready.set()
                    except Exception:
                        traceback.print_exc()
            except Exception:
                traceback.print_exc()
            time.sleep(CHECK_MINUTES * 60 if ready.is_set() else 20)
    threading.Thread(target=loop, daemon=True, name="database-sync").start()
