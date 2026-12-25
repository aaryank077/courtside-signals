"""Rate limits for a public server: questions per visitor, and AI-written
queries per visitor and in total (those cost money when an API key is set).

Sliding windows kept in memory; a restart clears them, which is fine for
abuse limits. Off unless COURTSIDE_RATE_LIMIT=1 (turn it on when the site
goes public); the limits can be changed with environment variables.

    LIMITS.check("ask", ip)   -> None if allowed, else seconds to wait
    LIMITS.ai_allowed(ip)     -> whether this visitor may use the AI fallback now
    LIMITS.charge_ai(ip)      -> record one AI call
"""

import os
import threading
import time
from collections import defaultdict, deque


def _env(name, default):
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


# (count, window seconds): every window must have room
RULES = {
    "ask": [(_env("COURTSIDE_ASK_PER_MIN", 20), 60), (_env("COURTSIDE_ASK_PER_DAY", 500), 86400)],
    "ai": [(_env("COURTSIDE_AI_PER_VISITOR_DAY", 25), 86400)],
    "ai_total": [(_env("COURTSIDE_AI_PER_DAY", 300), 86400)],
}


class Limiter:
    def __init__(self, rules=RULES, clock=time.time):
        self.rules, self.clock = rules, clock
        self.hits = defaultdict(deque)   # (kind, key) -> timestamps
        self.lock = threading.Lock()

    def _wait(self, kind, key, now):
        q = self.hits[(kind, key)]
        longest = max(w for _, w in self.rules[kind])
        while q and q[0] <= now - longest:
            q.popleft()
        wait = 0.0
        for count, window in self.rules[kind]:
            inside = [t for t in q if t > now - window]
            if len(inside) >= count:
                wait = max(wait, inside[-count] + window - now)
        return wait

    def check(self, kind, key):
        """Record a hit and return None, or return seconds to wait (not recorded)."""
        with self.lock:
            now = self.clock()
            wait = self._wait(kind, key, now)
            if wait > 0:
                return max(1, int(wait + 0.999))
            self.hits[(kind, key)].append(now)
            if len(self.hits) > 50_000:  # forget idle visitors
                for k in [k for k, q in self.hits.items() if not q]:
                    del self.hits[k]
            return None

    def ai_allowed(self, key):
        with self.lock:
            now = self.clock()
            return self._wait("ai", key, now) == 0 and self._wait("ai_total", "all", now) == 0

    def charge_ai(self, key):
        with self.lock:
            now = self.clock()
            self.hits[("ai", key)].append(now)
            self.hits[("ai_total", "all")].append(now)


# Off until the site is public: set COURTSIDE_RATE_LIMIT=1 when deploying.
ENABLED = os.environ.get("COURTSIDE_RATE_LIMIT") == "1"


class _Off:
    """Stands in for the limiter while rate limiting is off."""
    def check(self, kind, key):
        return None

    def ai_allowed(self, key):
        return True

    def charge_ai(self, key):
        pass


LIMITS = Limiter() if ENABLED else _Off()


def _last_forwarded(handler):
    """The address the nearest proxy added: the end of the last X-Forwarded-For
    line (a visitor can send a line of their own before it)."""
    lines = handler.headers.get_all("X-Forwarded-For") or []
    return (lines[-1].split(",")[-1].strip() if lines else "") or handler.client_address[0]


def client_ip(handler):
    """The visitor's address. Behind a host's proxy (Fly, Render, Railway) set
    COURTSIDE_TRUST_PROXY to the header that host's proxy sets itself
    ("CF-Connecting-IP" on Render, "Fly-Client-IP" on Fly). Where the proxy only
    adds to X-Forwarded-For (Cloud Run), name that: a visitor can write anything
    at its start, so only the last address, the proxy's own, is used. With "1"
    the usual headers are tried in turn, and a visitor can send one of those to
    dodge the limits."""
    trusted = (os.environ.get("COURTSIDE_TRUST_PROXY") or "").strip()
    if trusted.lower() == "x-forwarded-for":
        return _last_forwarded(handler)
    if trusted not in ("", "0", "1"):
        if handler.headers.get(trusted):
            return handler.headers[trusted].strip()
        # not there: the last forwarded address is the one the nearest proxy added
        return _last_forwarded(handler)
    if os.environ.get("COURTSIDE_TRUST_PROXY") == "1":
        for header in ("Fly-Client-IP", "X-Real-IP"):
            if handler.headers.get(header):
                return handler.headers[header].strip()
        forwarded = handler.headers.get("X-Forwarded-For")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return handler.client_address[0]
