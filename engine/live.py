"""Live scores from ESPN's public scoreboard (one request returns every game of
the day: score, quarter, clock, final).

NBA.com's live scoreboard refuses scripted requests, so this uses ESPN, which
the headlines already read. The result is shared by every visitor and cached:
10 seconds while a game is on, otherwise 5 minutes or until the next tip-off,
and nothing is fetched unless someone asks (the web page polls /api/live every
15 seconds, only while a game it shows is live or due). That's at most six small
requests a minute from the server, however many people are watching.

With COURTSIDE_OFFLINE=1 nothing is fetched.
"""

import json
import threading
import time
import urllib.request
from datetime import datetime

from engine.fetch import no_network

URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
LIVE_TTL, DUE_TTL, IDLE_TTL = 10, 30, 300      # due: tip-off time has come, but the game isn't live yet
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


def keep_for(games, now):
    """Seconds these scores stay good: short during a game, and never past the next tip-off."""
    if any(g["state"] == "in" for g in games):
        return LIVE_TTL
    waits = []
    for g in games:
        if g["state"] == "pre" and g["start"]:
            try:
                waits.append(datetime.fromisoformat(g["start"].replace("Z", "+00:00")).timestamp() - now)
            except ValueError:
                pass
    # one that's hours late is postponed, not about to start
    waits = [w for w in waits if w > -3 * 3600]
    return max(DUE_TTL, min(IDLE_TTL, min(waits))) if waits else IDLE_TTL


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
            _cache.update(at=time.time(), ttl=DUE_TTL)   # try again shortly
            return _cache["games"]
        _cache.update(at=time.time(), ttl=keep_for(games, time.time()), games=games)
        return games
