"""Keeping a small server inside its memory limit.

COURTSIDE_MEMORY_MB is the memory the host allows (512 on Render's free plan;
unset, nothing here does anything). Whole-table reads (engine/frames.py) are
what fills it: they're worth keeping while there's room, and are dropped, with
the freed memory handed back to the system, once the process passes SHARE of
the limit. The next question that needs one reads it again.
"""

import ctypes
import gc
import os

LIMIT_MB = float(os.environ.get("COURTSIDE_MEMORY_MB") or 0)
SHARE = 0.5     # the largest question needs about 200 MB on top of what's kept


def used_mb():
    """This process's memory, or None where /proc doesn't exist (macOS)."""
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e6
    except (OSError, ValueError):
        return None


def release():
    """Give freed memory back; Linux otherwise keeps it for the process."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def trim():
    """After a piece of work. Returns whether the kept tables were dropped."""
    used = used_mb()
    if not LIMIT_MB or used is None or used < LIMIT_MB * SHARE:
        return False
    release()                       # often enough by itself
    if used_mb() < LIMIT_MB * SHARE:
        return False
    from engine import frames, handlers
    frames.clear()
    handlers._COACH_CACHE.clear()
    release()
    return True
