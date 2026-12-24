"""Precomputed results for the home page and Projections tab, so a visitor
never waits on a computation.

Each snapshot is built in the background, kept in memory and saved as JSON in
cache/ (so a restarted server serves it at once), and rebuilt shortly before
it goes stale. A request always gets the latest finished copy, however old;
only the very first build on a new machine has nothing to show yet.

    snap = Snapshot("findings", build_fn, ttl=1800)
    snap.get()        # latest copy, or None before the first build ever
    start_warmer([snap, ...])   # build missing/stale ones now, then keep them fresh
"""

import json
import threading
import time
import traceback
from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
REFRESH_EARLY = 0.8   # rebuild once a copy is 80% of the way to stale
CHECK_EVERY = 30      # seconds between staleness checks
RETRY_AFTER = 600     # seconds before a build that failed or came back empty is tried again


class Snapshot:
    def __init__(self, name, build, ttl, stale=None):
        """build() -> JSON-able data. ttl in seconds; stale(saved_at) can
        override (e.g. projections go stale when the date changes)."""
        self.name, self.build_fn, self.ttl, self.stale_fn = name, build, ttl, stale
        self.path = CACHE_DIR / f"{name}.json"
        self.data, self.saved_at = None, 0.0
        self.lock = threading.Lock()
        self.building = False
        self.pinned = False   # its copies come with the database; never build here
        self.done = threading.Event()
        self._load()

    def _load(self):
        try:
            blob = json.loads(self.path.read_text())
            self.data, self.saved_at = blob["data"], blob["saved_at"]
            self.done.set()
        except Exception:
            pass

    def adopt(self, data, saved_at, pin=True):
        """Serve a copy built elsewhere (it came with the database). Unpinned,
        it's only a starting point: rebuilt here once it's stale."""
        if not pin and self.data is not None and self.saved_at > saved_at:
            return              # ours is newer
        self.data, self.saved_at, self.pinned = data, saved_at, pin
        self.done.set()

    def stale(self, early=1.0):
        if self.data is None:
            return True
        if self.pinned:
            return False
        if self.stale_fn:
            return self.stale_fn(self.saved_at)
        return time.time() - self.saved_at > self.ttl * early

    def get(self, wait=0):
        """The latest copy at once. If there has never been one, wait up to
        `wait` seconds for the first build."""
        if self.data is None:
            self.refresh()
            if wait:
                self.done.wait(wait)
        elif self.stale():
            self.refresh()
        return self.data

    def refresh(self, block=False):
        """Rebuild in the background (once at a time)."""
        with self.lock:
            if self.building:
                return
            self.building = True
        if block:
            self._run()
        else:
            threading.Thread(target=self._run, daemon=True, name=f"snapshot-{self.name}").start()

    def _run(self):
        started = time.time()
        try:
            data = self.build_fn()
            if data is None or (not data and self.data):
                return  # a failed or empty build never replaces a good copy
            # round-trip through JSON so memory and disk serve the same thing
            text = json.dumps({"saved_at": time.time(), "data": data}, ensure_ascii=False, default=str)
            blob = json.loads(text)
            CACHE_DIR.mkdir(exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(text)
            tmp.replace(self.path)
            self.data, self.saved_at = blob["data"], blob["saved_at"]
            self.done.set()
            print(f"  [{self.name}] built in {time.time() - started:.1f}s")
        except Exception:
            traceback.print_exc()
        finally:
            with self.lock:
                self.building = False


def start_warmer(snapshots, after=None):
    """Build anything missing or stale now, one at a time (they share the
    database), then keep checking and rebuild each a little before it goes
    stale, so requests never trigger the work themselves. A build that fails is tried
    again after RETRY_AFTER. `after`: an Event to wait for first (the database)."""
    tried = {}

    def loop():
        if after is not None:
            after.wait()
        while True:
            for s in snapshots:
                if s.stale(early=REFRESH_EARLY) and not s.building \
                        and time.time() - tried.get(s.name, 0) > RETRY_AFTER:
                    tried[s.name] = time.time()
                    s.refresh(block=True)
            time.sleep(CHECK_EVERY)
    threading.Thread(target=loop, daemon=True, name="snapshot-warmer").start()
