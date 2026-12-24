"""Live scores from ESPN's public scoreboard (one request returns every game of
the day: score, quarter, clock, final).

NBA.com's live scoreboard refuses scripted requests, so this uses ESPN, which
the headlines already read. The result is shared by every visitor and cached:
30 seconds while a game is on, 5 minutes otherwise, and nothing is fetched
unless someone asks (the web page polls /api/live only while a game it shows
is live or about to start). That keeps it to a few hundred small requests on
a busy night, from the server, however many people are watching.

With COURTSIDE_OFFLINE=1 nothing is fetched.
"""

import json
import threading
import time
import urllib.request

from engine.fetch import no_network

URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
LIVE_TTL, IDLE_TTL = 30, 300
# ESPN's abbreviations where they differ from NBA.com's
CODES = {"GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS"}

_cache = {"at": 0.0, "ttl": 0, "games": []}
_lock = threading.Lock()


def parse(payload):
    """ESPN scoreboard JSON -> [{key, away, home, state, detail, period, clock,
    away_score, home_score, start}], key = "AWAY@HOME" in NBA.com codes."""
    out = []
    for e in payload.get("events", []):
        comp = (e.get("competitions") or [{}])[0]
        sides = {c.get("homeAway"): c for c in comp.get("competitors", [])}
        if "home" not in sides or "away" not in sides:
            continue
        code = lambda c: CODES.get(c["team"]["abbreviation"], c["team"]["abbreviation"])
        st = e.get("status", {})
        kind = st.get("type", {})
        away, home = code(sides["away"]), code(sides["home"])
        out.append({
            "key": f"{away}@{home}", "away": away, "home": home,
            "state": kind.get("state", "pre"),            # pre | in | post
            "detail": kind.get("shortDetail", ""),        # "7:45 - 4th", "Final", "Halftime"
            "period": st.get("period", 0), "clock": st.get("displayClock", ""),
            "away_score": int(sides["away"].get("score") or 0),
            "home_score": int(sides["home"].get("score") or 0),
            "start": e.get("date", ""),
        })
    return out


def scores():
    """Today's games with live scores, from the shared cache (refetched when
    it's older than its TTL). On a failed fetch the last copy is kept."""
    with _lock:
        if time.time() - _cache["at"] < _cache["ttl"] or no_network():
            return _cache["games"]
        try:
            req = urllib.request.Request(URL, headers={"User-Agent": "courtside-signals/0.1"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                games = parse(json.load(resp))
        except (OSError, ValueError):
            _cache.update(at=time.time(), ttl=LIVE_TTL)   # try again shortly
            return _cache["games"]
        live = any(g["state"] == "in" for g in games)
        _cache.update(at=time.time(), ttl=LIVE_TTL if live else IDLE_TTL, games=games)
        return games
