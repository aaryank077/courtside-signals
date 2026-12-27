"""Full box scores: live ones, the last few days' from ESPN with quarter scores,
starters and who sat out, and any older game from what's stored.

    game(conn, game_id)   one game: both teams' players, totals and quarters
    recent(conn)          finished games of the last two days, for the home page

A finished game is asked for once and kept, a live one for LIVE_TTL seconds, so
ESPN sees a few requests a night however many people are reading. The daily job
saves what the games table has no room for (game_extras: quarters, starters,
points in the paint, lead changes...), so those stay after ESPN isn't asked.

    game_extras(game_id, event, body)
"""

import json
import threading
import time
from collections import OrderedDict

import pandas as pd

from engine.vocab import CURRENT_SEASON

LIVE_TTL = 15
RECENT_DAYS = 3         # ask ESPN about these; older games are complete here
KEPT = 60
CREATE = "CREATE TABLE IF NOT EXISTS game_extras (game_id TEXT PRIMARY KEY, event TEXT, body TEXT)"
LINE = ["min", "pts", "reb", "ast", "stl", "blk", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "tov", "pf", "plus_minus"]
EXTRAS = {"pointsInPaint": "paint", "fastBreakPoints": "fast_break", "turnoverPoints": "off_turnovers", "largestLead": "largest_lead", "leadChanges": "lead_changes"}

_kept = OrderedDict()       # game id -> (when, seconds good for, the game)
_events = {}                # day -> {"AWAY@HOME": ESPN's id}
_lock = threading.Lock()


# ---------------------------------------------------------------- reading ESPN's

def parse(payload):
    """ESPN's game summary -> {state, detail, home, away}, each side with abbr,
    score, quarters, players (starters first), totals, extras and who sat out."""
    from engine.boxscores import BOX, PAIRS, _code, _number
    top = payload["header"]["competitions"][0]
    kind = top["status"]["type"]
    out = {"state": kind.get("state", "pre"), "detail": kind.get("shortDetail", "")}
    for c in top["competitors"]:
        out[c["homeAway"]] = {"abbr": _code(c["team"]), "score": int(_number(c.get("score"))), "quarters": [int(_number(x.get("displayValue"))) for x in c.get("linescores") or []],
                              "players": [], "sat": [], "extras": {}}
    side = {out[w]["abbr"]: out[w] for w in ("home", "away")}
    for t in payload.get("boxscore", {}).get("teams") or []:
        got = {s["name"]: s.get("displayValue") for s in t.get("statistics") or []}
        if _code(t["team"]) in side:
            side[_code(t["team"])]["extras"] = {ours: int(_number(got[theirs])) for theirs, ours in EXTRAS.items() if got.get(theirs)}
    for block in payload.get("boxscore", {}).get("players") or []:
        me = side.get(_code(block["team"]))
        if me is None or not block.get("statistics"):
            continue
        table = block["statistics"][0]
        for a in table["athletes"]:
            name = a["athlete"]["displayName"]
            if a.get("didNotPlay") or not a.get("stats"):
                me["sat"].append({"name": name, "why": (a.get("reason") or "").capitalize().replace("Coach's decision", "coach's decision")})
                continue
            s = dict(zip(table["keys"], a["stats"]))
            row = {ours: int(_number(s.get(theirs))) for theirs, ours in BOX.items()}
            for theirs, ours in PAIRS.items():
                row.update(zip(ours, (int(_number(x)) for x in (s.get(theirs) or "0-0").split("-"))))
            me["players"].append({"name": name, "starter": bool(a.get("starter")), **{k: row[k] for k in LINE}})
    for w in ("home", "away"):
        out[w]["totals"] = _totals(out[w]["players"])
    return out


def _totals(players):
    return {k: sum(p[k] or 0 for p in players) for k in LINE if k not in ("min", "plus_minus")}


def save(conn, game_id, event, payload):
    """Keep a finished game's extras (engine/boxscores.py reads every game anyway)."""
    g = parse(payload)
    body = {w: {"quarters": g[w]["quarters"], "extras": g[w]["extras"], "sat": g[w]["sat"], "starters": [p["name"] for p in g[w]["players"] if p["starter"]]} for w in ("home", "away")}
    conn.execute(CREATE)
    conn.execute("INSERT OR REPLACE INTO game_extras VALUES (?, ?, ?)", (game_id, str(event), json.dumps(body, ensure_ascii=False)))


# ---------------------------------------------------------------- one game

def _scheduled(conn, game_id):
    try:
        row = conn.execute("SELECT date_est, start_utc, home, away, status, arena FROM schedule WHERE game_id = ?", (game_id,)).fetchone()
    except Exception:
        return None
    return dict(zip(("day", "start", "home", "away", "status", "arena"), row)) if row else None


def _event(day, key):
    """ESPN's id for a game, from its scoreboard for that day."""
    from engine.boxscores import BASE, _code, _get
    if key not in _events.get(day, {}):
        found = {}
        for e in _get(f"{BASE}/scoreboard?dates={day.replace('-', '')}").get("events") or []:
            sides = {c["homeAway"]: _code(c["team"]) for c in e["competitions"][0]["competitors"]}
            found[f"{sides.get('away')}@{sides.get('home')}"] = e["id"]
        _events[day] = found
    return _events[day].get(key)


def _espn(when):
    from engine.boxscores import BOX_URL, _get
    event = _event(when["day"], f"{when['away']}@{when['home']}")
    return parse(_get(BOX_URL.format(event=event))) if event else None


def _stored(conn, game_id):
    """The game from the games or playoff_games table, with any extras saved."""
    for table in ("games", "playoff_games"):
        try:
            q = pd.read_sql(f"SELECT player_id AS id, player_name AS name, substr(matchup, 1, 3) AS team, matchup, game_date, season_id, {', '.join(LINE)} FROM {table} WHERE game_id = ? ORDER BY min DESC",
                            conn, params=[game_id])
        except pd.errors.DatabaseError:       # a table this database doesn't have
            continue
        if len(q):
            break
    else:
        return None
    home = next((m[:3] for m in q["matchup"] if "@" not in m), None)
    teams = list(dict.fromkeys(q["team"]))
    if home is None or len(teams) != 2:
        return None
    try:
        row = conn.execute("SELECT body FROM game_extras WHERE game_id = ?", (game_id,)).fetchone()
    except Exception:
        row = None
    more = json.loads(row[0]) if row else {}
    out = {"state": "post", "detail": "Final", "day": pd.to_datetime(q["game_date"].iloc[0]).strftime("%Y-%m-%d"), "playoffs": table == "playoff_games",
           "season": f"{str(q['season_id'].iloc[0])[1:]}-{str(int(str(q['season_id'].iloc[0])[1:]) + 1)[-2:]}"}
    for t in teams:
        w, x = ("home", more.get("home", {})) if t == home else ("away", more.get("away", {}))
        from engine.advanced import key
        first = {key(n) for n in x.get("starters", [])}
        # a stat nobody has wasn't kept that year: left out rather than shown as 0
        kept = [k for k in LINE if q[k].notna().any()]
        players = [{"id": int(r["id"]), "name": r["name"], "starter": key(r["name"]) in first, **{k: None if k not in kept or pd.isna(r[k]) else int(r[k]) for k in LINE}} for r in q[q["team"] == t].to_dict("records")]
        players.sort(key=lambda p: not p["starter"])
        out[w] = {"abbr": t, "players": players, "sat": x.get("sat", []), "quarters": x.get("quarters", []), "extras": x.get("extras", {}), "totals": {k: v if k in kept else None for k, v in _totals(players).items()}}
        out[w]["score"] = out[w]["totals"]["pts"]
    return out


def _finish(conn, g, game_id, when=None):
    """Names, ids for links, and the date: the same for every source."""
    from engine import champions
    from engine.discipline import _key
    names = champions.team_names(conn)
    day = g.get("day") or when["day"]
    season = g.get("season") or CURRENT_SEASON
    ids = {}
    if any("id" not in p for w in ("home", "away") for p in g[w]["players"]):
        ids = {_key(n): int(i) for i, n in conn.execute("SELECT DISTINCT player_id, player_name FROM games WHERE season_id = ?", (f"2{CURRENT_SEASON[:4]}",))}
    for w in ("home", "away"):
        g[w]["name"] = champions.team_name(names, g[w]["abbr"], season)
        for p in g[w]["players"]:
            p.setdefault("id", ids.get(_key(p["name"])))
    return {**g, "game_id": game_id, "day": day, "date": pd.Timestamp(day).strftime("%A, %B %-d, %Y"), "start": (when or {}).get("start"), "arena": (when or {}).get("arena") or ""}


def game(conn, game_id, now=None):
    """The box score for a game id, or None if there's no such game."""
    from engine.fetch import no_network
    now = now or time.time()
    with _lock:
        hit = _kept.get(game_id)
        if hit and now - hit[0] < hit[1]:
            _kept.move_to_end(game_id)
            return hit[2]
    when = _scheduled(conn, game_id)
    g = None
    if when and not no_network() and pd.Timestamp(now, unit="s") - pd.Timestamp(when["day"]) < pd.Timedelta(days=RECENT_DAYS + 1) and pd.Timestamp(when["day"]) - pd.Timestamp(now, unit="s") < pd.Timedelta(days=1):
        try:
            g = _espn(when)
        except Exception as e:
            print(f"  [box] ESPN: {e!r}", flush=True)
    if not g or not (g["home"]["players"] or g["state"] == "pre"):
        g = _stored(conn, game_id) or g
    if not g:
        if not when:
            return None
        g = {"state": "pre", "detail": "", **{w: {"abbr": when[w], "score": 0, "quarters": [], "players": [], "sat": [], "extras": {}, "totals": {}} for w in ("home", "away")}}
    out = _finish(conn, g, game_id, when)
    good = 6 * 3600 if out["state"] == "post" else LIVE_TTL if out["state"] == "in" else 60
    with _lock:
        _kept[game_id] = (now, good, out)
        while len(_kept) > KEPT:
            _kept.popitem(last=False)
    return out


def forget():
    """The data changed: a finished game may be in it now, with corrections."""
    with _lock:
        _kept.clear()


# ---------------------------------------------------------------- the home page

def recent(conn, live=(), today=None):
    """Games finished today or yesterday (US Eastern), newest first, with each
    side's top scorer where it's stored: [{game_id, day, away, home, ...}]."""
    today = pd.Timestamp(today or pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d"))
    since = (today - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    try:
        rows = conn.execute("SELECT game_id, date_est, start_utc, away, home, away_score, home_score, status FROM schedule WHERE date_est BETWEEN ? AND ? ORDER BY start_utc DESC", (since, today.strftime("%Y-%m-%d"))).fetchall()
    except Exception:
        return []
    # finished since the last update: ESPN's scoreboard has it before the database
    done = {(g["key"], g["start"][:13]): g for g in live or () if g["state"] == "post"}
    out = []
    for gid, day, start, away, home, a, h, status in rows:
        g = done.get((f"{away}@{home}", str(start)[:13]))
        if status != 3 and not g:
            continue
        if g:
            a, h = g["away_score"], g["home_score"]
        top = {t: (n, int(p)) for t, n, p in conn.execute("SELECT substr(matchup, 1, 3), player_name, MAX(pts) FROM games WHERE game_id = ? GROUP BY 1", (gid,))}
        out.append({"game_id": gid, "day": day, "start_utc": start, "away": {"abbr": away, "score": int(a or 0), "top": top.get(away)}, "home": {"abbr": home, "score": int(h or 0), "top": top.get(home)}})
    return out
