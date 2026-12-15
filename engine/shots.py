"""Shot value: points per shot by spot and shot type, against a league baseline.

Data (nba_api, stored in courtside.db, refreshed at most once a day):
- shots: every field-goal attempt for a player-season (ShotChartDetail):
  location, distance, zone, action type ("Turnaround Jump Shot"), clock, made.
  Available from 1996-97; the feed lags a day or two behind games.
- zone_averages: league FG% for every zone that season (same response).
- shot_splits: season-level tracking splits (PlayerDashPtShots): FG% by closest
  defender distance, shot clock, dribbles and touch time. Per player-season,
  not per shot.

"Expected" points here are location-only: what a league-average shooter makes
from the same zones, times the shot's value. Real shot-quality models (defender
position, coverage, shot type) need the NBA's licensed per-shot tracking data,
which isn't public, so the tracking splits are shown alongside rather than
folded into one number.
"""

from datetime import date

import pandas as pd

from engine.fetch import _last_refresh, _mark_refreshed, _say, offline, with_retries
from engine.vocab import CURRENT_SEASON

FIRST_SHOT_SEASON = "1996-97"
ZONE_KEY = ["zone_basic", "zone_area", "zone_range"]

# words in a question -> a case-insensitive piece of ACTION_TYPE
ACTIONS = {
    "turnaround": "Turnaround", "fadeaway": "Fadeaway", "fade away": "Fadeaway",
    "pull up": "Pullup", "pullup": "Pullup", "step back": "Step Back",
    "stepback": "Step Back", "floater": "Floating", "floaters": "Floating",
    "hook": "Hook", "hook shot": "Hook", "hook shots": "Hook", "dunk": "Dunk",
    "dunks": "Dunk", "layup": "Layup", "layups": "Layup", "alley oop": "Alley Oop",
    "tip in": "Tip", "putback": "Putback", "putbacks": "Putback",
    "driving": "Driving", "cutting": "Cutting", "jumper": "Jump", "jumpers": "Jump",
    "jump shot": "Jump", "jump shots": "Jump", "bank shot": "Bank",
}

# words in a question -> (column, value or list of values)
ZONES = {
    "mid range": ("zone_basic", ["Mid-Range"]),
    "midrange": ("zone_basic", ["Mid-Range"]),
    "paint": ("zone_basic", ["In The Paint (Non-RA)", "Restricted Area"]),
    "restricted area": ("zone_basic", ["Restricted Area"]),
    "at the rim": ("zone_basic", ["Restricted Area"]),
    "corner three": ("zone_basic", ["Left Corner 3", "Right Corner 3"]),
    "corner threes": ("zone_basic", ["Left Corner 3", "Right Corner 3"]),
    "corner 3": ("zone_basic", ["Left Corner 3", "Right Corner 3"]),
    "corner 3s": ("zone_basic", ["Left Corner 3", "Right Corner 3"]),
    "above the break": ("zone_basic", ["Above the Break 3"]),
}

SPLITS = {"ClosestDefenderShooting": ("defender", "CLOSE_DEF_DIST_RANGE"),
          "ShotClockShooting": ("shot_clock", "SHOT_CLOCK_RANGE"),
          "DribbleShooting": ("dribbles", "DRIBBLE_RANGE"),
          "TouchTimeShooting": ("touch", "TOUCH_TIME_RANGE")}


class NoShots(Exception):
    pass


# ---------------------------------------------------------------- fetching

def _fresh(conn, key, season):
    """Past seasons are fetched once; the current season once a day."""
    last = _last_refresh(conn, key)
    return last is not None and (season != CURRENT_SEASON or last == date.today().isoformat())


def ensure_shots(conn, player_id, season):
    """Store a player's shots and that season's league zone averages."""
    key = f"shots:{player_id}:{season}"
    if offline() or _fresh(conn, key, season):
        return
    from nba_api.stats.endpoints import shotchartdetail
    frames = with_retries(lambda: shotchartdetail.ShotChartDetail(
        player_id=player_id, team_id=0, season_nullable=season,
        season_type_all_star="Regular Season", context_measure_simple="FGA",
        timeout=30).get_data_frames(), f"shot chart {season}")
    if frames is None:
        _say("Couldn't fetch the shot chart; using what's stored.")
        return
    shots, league = frames[0], frames[1]
    shots = shots.rename(columns=str.lower).rename(columns={
        "shot_zone_basic": "zone_basic", "shot_zone_area": "zone_area",
        "shot_zone_range": "zone_range", "shot_distance": "distance",
        "shot_made_flag": "made"}).assign(season=season)
    shots = shots[["player_id", "player_name", "season", "game_id", "game_event_id",
                   "game_date", "period", "minutes_remaining", "seconds_remaining",
                   "action_type", "shot_type", *ZONE_KEY, "distance", "loc_x", "loc_y",
                   "made", "htm", "vtm"]]
    league = league.rename(columns=str.lower).rename(columns={
        "shot_zone_basic": "zone_basic", "shot_zone_area": "zone_area",
        "shot_zone_range": "zone_range"}).assign(season=season)
    league = league[["season", *ZONE_KEY, "fga", "fgm", "fg_pct"]]
    for table, frame, where, args in (
            ("shots", shots, "player_id = ? AND season = ?", (player_id, season)),
            ("zone_averages", league, "season = ?", (season,))):
        try:
            conn.execute(f"DELETE FROM {table} WHERE {where}", args)
        except Exception:
            pass  # table doesn't exist yet; to_sql creates it
        frame.to_sql(table, conn, if_exists="append", index=False)
    _mark_refreshed(conn, key)


def ensure_shot_splits(conn, player_id, season):
    """Store a player-season's tracking splits (defender distance, shot clock, ...)."""
    key = f"splits:{player_id}:{season}"
    if offline() or _fresh(conn, key, season):
        return
    from nba_api.stats.endpoints import playerdashptshots
    resp = with_retries(lambda: playerdashptshots.PlayerDashPtShots(
        player_id=player_id, team_id=0, season=season, timeout=30).get_dict(),
        f"tracking splits {season}")
    if resp is None:
        return
    rows = []
    for rs in resp["resultSets"]:
        if rs["name"] not in SPLITS:
            continue
        split, range_col = SPLITS[rs["name"]]
        for r in rs["rowSet"]:
            d = dict(zip(rs["headers"], r))
            rows.append({"player_id": player_id, "season": season, "split": split,
                         "range": d[range_col], "fga": d["FGA"], "fg_pct": d["FG_PCT"],
                         "efg_pct": d["EFG_PCT"], "fg3a": d["FG3A"]})
    try:
        conn.execute("DELETE FROM shot_splits WHERE player_id = ? AND season = ?",
                     (player_id, season))
    except Exception:
        pass
    if rows:
        pd.DataFrame(rows).to_sql("shot_splits", conn, if_exists="append", index=False)
    _mark_refreshed(conn, key)


# ---------------------------------------------------------------- analysis

def load(conn, player_id, season):
    """(shots with pts and expected pts, zone averages) for a player-season."""
    try:
        shots = pd.read_sql("SELECT * FROM shots WHERE player_id = ? AND season = ?",
                            conn, params=(player_id, season))
        zones = pd.read_sql("SELECT * FROM zone_averages WHERE season = ?",
                            conn, params=(season,))
    except Exception:
        raise NoShots(season)
    if shots.empty:
        raise NoShots(season)
    shots["value"] = shots["shot_type"].str[0].astype(int)
    shots["pts"] = shots["made"] * shots["value"]
    zones = zones.assign(lg_pct=zones["fgm"] / zones["fga"].where(zones["fga"] > 0))
    shots = shots.merge(zones[[*ZONE_KEY, "lg_pct"]], on=ZONE_KEY, how="left")
    shots["xpts"] = shots["lg_pct"].fillna(0) * shots["value"]
    return shots, zones


def filter_shots(shots, action=None, zone=None, late=False, threes=None):
    out = shots
    if action:
        out = out[out["action_type"].str.contains(action, case=False, regex=False)]
    if zone:
        col, values = ZONES[zone] if isinstance(zone, str) else zone
        out = out[out[col].isin(values)]
    if threes is not None:
        out = out[out["value"] == (3 if threes else 2)]
    if late:
        # end of the 4th quarter or overtime: the final 24 seconds
        out = out[(out["period"] >= 4) & (out["minutes_remaining"] == 0)
                  & (out["seconds_remaining"] <= 24)]
    return out


def summary(shots):
    n = len(shots)
    return {"fga": n, "fgm": int(shots["made"].sum()),
            "pps": float(shots["pts"].mean()) if n else float("nan"),
            "xpps": float(shots["xpts"].mean()) if n else float("nan")}


def by_zone(shots, min_fga=1):
    g = (shots.groupby(["zone_basic", "zone_area"])
         .agg(fga=("pts", "size"), fgm=("made", "sum"), pps=("pts", "mean"),
              league_pps=("xpts", "mean"))
         .reset_index())
    g = g[g["fga"] >= min_fga]
    g["fg_pct"] = (g["fgm"] / g["fga"]).round(3)
    g["pps"], g["league_pps"] = g["pps"].round(2), g["league_pps"].round(2)
    g["vs_league"] = (g["pps"] - g["league_pps"]).round(2)
    return g.sort_values("fga", ascending=False)[
        ["zone_basic", "zone_area", "fga", "fgm", "fg_pct", "pps", "league_pps", "vs_league"]]


HEX_RADIUS = 20       # court units are tenths of a foot: hexes about 3.5 ft across
HEX_PRIOR = 8         # shots of the zone's rate mixed into each hex's rate
COURT_MAX_Y = 340     # the chart shows 34 ft from the baseline; drops heaves


def court_hexes(shots, radius=HEX_RADIUS, prior=HEX_PRIOR):
    """Shots binned into hexes on the half court, for a shot-chart graphic.

    Each hex: center (x, y) in court units (hoop at 0,0; y away from the
    basket), fga, fgm, pps, and vs: points per shot against a league-average
    shooter from the same zone. Hexes hold a handful of shots, so vs is shrunk
    toward the player's zone-level figure (prior shots' worth) rather than
    swinging on one make.
    """
    import math
    s = shots[shots["loc_y"] <= COURT_MAX_Y]
    if s.empty:
        return []
    zone = by_zone(s).set_index(["zone_basic", "zone_area"])["vs_league"]
    diff = s["pts"] - s["xpts"]
    zone_vs = [zone.get((b, a), 0.0) for b, a in zip(s["zone_basic"], s["zone_area"])]
    # pointy-top axial hex coordinates, rounded to the nearest hex
    x, y = s["loc_x"].astype(float), s["loc_y"].astype(float)
    q = (math.sqrt(3) / 3 * x - y / 3) / radius
    r = (2 / 3 * y) / radius
    keys = []
    for qf, rf in zip(q, r):
        cx, cz = qf, rf
        cy = -cx - cz
        rx, ry, rz = round(cx), round(cy), round(cz)
        dx, dy, dz = abs(rx - cx), abs(ry - cy), abs(rz - cz)
        if dx > dy and dx > dz:
            rx = -ry - rz
        elif dy <= dz:
            rz = -rx - ry
        keys.append((rx, rz))
    bins = {}
    for key, pts, made, d, zv in zip(keys, s["pts"], s["made"], diff, zone_vs):
        b = bins.setdefault(key, [0, 0, 0.0, 0.0, 0.0])
        b[0] += 1; b[1] += int(made); b[2] += pts; b[3] += d; b[4] += zv
    out = []
    for (hq, hr), (n, made, pts, d, zv) in bins.items():
        out.append({"x": round(radius * math.sqrt(3) * (hq + hr / 2), 1),
                    "y": round(radius * 1.5 * hr, 1),
                    "fga": n, "fgm": made, "pps": round(float(pts) / n, 2),
                    "vs": round(float(d + prior * zv / n) / (n + prior), 2)})
    return sorted(out, key=lambda h: -h["fga"])


def splits(conn, player_id, season):
    try:
        return pd.read_sql("SELECT split, range, fga, fg_pct, efg_pct FROM shot_splits "
                           "WHERE player_id = ? AND season = ?", conn, params=(player_id, season))
    except Exception:
        return pd.DataFrame()
