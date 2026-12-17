"""Snapshot tests: requests get the saved copy at once, stale copies are
served while they rebuild, and a failed build never replaces a good copy.

    venv/bin/python tests/test_snapshots.py
"""

import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import snapshots  # noqa: E402


def _snap(build, ttl=60):
    snapshots.CACHE_DIR = Path(tempfile.mkdtemp())
    return snapshots.Snapshot("t", build, ttl=ttl)


def test_first_build_then_instant():
    calls = []
    s = _snap(lambda: calls.append(1) or {"n": len(calls)})
    assert s.get(wait=5) == {"n": 1}
    t = time.time()
    assert s.get() == {"n": 1} and time.time() - t < 0.01 and len(calls) == 1


def test_saved_copy_survives_restart():
    s = _snap(lambda: [1, 2, 3])
    s.refresh(block=True)
    again = snapshots.Snapshot("t", lambda: 1 / 0, ttl=60)  # a new process, same cache dir
    assert again.get() == [1, 2, 3]


def test_stale_served_while_rebuilding():
    def slow():
        time.sleep(0.3)
        return "new"
    s = _snap(slow, ttl=60)
    s.data, s.saved_at = "old", time.time() - 3600
    t = time.time()
    assert s.get() == "old" and time.time() - t < 0.05  # no wait
    time.sleep(0.6)
    assert s.get() == "new"


def test_failed_or_empty_build_keeps_copy():
    s = _snap(lambda: [], ttl=60)
    s.data, s.saved_at = ["good"], 0
    s.refresh(block=True)
    assert s.data == ["good"]
    s.build_fn = lambda: 1 / 0
    s.refresh(block=True)
    assert s.data == ["good"]


if __name__ == "__main__":
    failed = 0
    for test in (test_first_build_then_instant, test_saved_copy_survives_restart,
                 test_stale_served_while_rebuilding, test_failed_or_empty_build_keeps_copy):
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {test.__name__}: {e!r}")
    sys.exit(1 if failed else 0)
