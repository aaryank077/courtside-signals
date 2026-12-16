"""Every player the app can name: nba_api's bundled list plus this season's players.

nba_api ships a static player list that lags a season or more behind, so
rookies (Darryn Peterson in 2026-27) are missing and a headline's "Peterson"
matches whichever Peterson the old list has. The current season's totals
(season_totals_all, refreshed daily by engine/upcoming.py) fill the gap.
"""

import sqlite3
import time

from nba_api.stats.static import players as static

from engine.vocab import CURRENT_SEASON

_TTL = 3600
_cache = {"ts": 0.0, "current": None}


def current_season():
    """{player_id: player_name} for everyone with a game this season, or {} when
    this season's totals aren't loaded. Re-read at most hourly."""
    if _cache["current"] is not None and time.time() - _cache["ts"] < _TTL:
        return _cache["current"]
    from engine.handlers import DB_PATH
    try:
        with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as conn:
            rows = conn.execute("SELECT player_id, player_name FROM season_totals_all "
                                "WHERE season = ? AND gp > 0", (CURRENT_SEASON,)).fetchall()
    except sqlite3.Error:
        rows = []
    _cache.update(ts=time.time(), current={int(pid): name for pid, name in rows})
    return _cache["current"]


def _split(name):
    first, _, last = name.partition(" ")
    return first, last or first


def get_players():
    """nba_api-style dicts ({id, full_name, first_name, last_name, is_active}),
    with this season's players marked active and any missing ones added."""
    current = current_season()
    out = []
    for p in static.get_players():
        out.append({**p, "is_active": p["is_active"] or p["id"] in current})
    known = {p["id"] for p in out}
    for pid, name in current.items():
        if pid not in known:
            first, last = _split(name)
            out.append({"id": pid, "full_name": name, "first_name": first, "last_name": last,
                        "is_active": True})
    return out


def get_active_players():
    """Players who count as active for last-name matching: this season's players
    when that season is loaded (a bundled-list "active" player who hasn't played
    since shouldn't claim a last name), else nba_api's active list."""
    current = current_season()
    if not current:
        return static.get_active_players()
    return [p for p in get_players() if p["id"] in current]
