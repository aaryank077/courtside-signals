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

import math
from datetime import date

import numpy as np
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

def _fresh(conn, key, season, max_age_days=0):
    """Past seasons are fetched once; the current season once a day, or once
    every max_age_days (the Projections tab's comparisons: weekly)."""
    last = _last_refresh(conn, key)
    if last is None:
        return False
    if season != CURRENT_SEASON:
        return True
    return (date.today() - date.fromisoformat(last)).days <= max_age_days


def ensure_shots(conn, player_id, season, max_age_days=0):
    """Store a player's shots and that season's league zone averages."""
    key = f"shots:{player_id}:{season}"
    if offline() or _fresh(conn, key, season, max_age_days):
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
    from engine import shotcharts
    try:
        zones = pd.read_sql("SELECT * FROM zone_averages WHERE season = ?",
                            conn, params=(season,))
    except Exception:
        raise NoShots(season)
    try:
        shots = pd.read_sql("SELECT * FROM shots WHERE player_id = ? AND season = ?",
                            conn, params=(player_id, season))
    except Exception:
        shots = pd.DataFrame()
    # NBA.com's own chart, unless ESPN's has more of his games by now
    espn = shotcharts.load(conn, player_id, season)
    if espn is not None and len(espn) > len(shots) * 1.02:
        shots = espn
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


# five broad zones for comparing where players shoot
AREAS = [("At the rim", ["Restricted Area"]), ("Rest of the paint", ["In The Paint (Non-RA)"]),
         ("Mid-range", ["Mid-Range"]), ("Corner 3", ["Left Corner 3", "Right Corner 3"]),
         ("Above-the-break 3", ["Above the Break 3"])]


def by_area(shots):
    """One row per broad zone: share of shots, FG%, points per shot, and the
    gap to a league-average shooter from the same spots."""
    n = len(shots)
    rows = []
    for name, basics in AREAS:
        s = shots[shots["zone_basic"].isin(basics)]
        rows.append({"area": name, "fga": len(s), "share": len(s) / n if n else 0.0,
                     "fg_pct": s["made"].mean() if len(s) else float("nan"),
                     "pps": s["pts"].mean() if len(s) else float("nan"),
                     "vs_league": (s["pts"] - s["xpts"]).mean() if len(s) else float("nan")})
    return pd.DataFrame(rows)


def career_seasons(conn, player_id):
    """Seasons a player played since shot charts began (1996-97), from games."""
    rows = conn.execute("SELECT DISTINCT season_id FROM games WHERE player_id = ?", (player_id,)).fetchall()
    seasons = sorted(f"{int(str(r[0])[1:])}-{str(int(str(r[0])[1:]) + 1)[-2:]}" for r in rows)
    return [s for s in seasons if s >= FIRST_SHOT_SEASON]


def ensure_career(conn, player_id, pause=0.6):
    """Every season's shots for a player: one nba_api call per season not
    stored yet (past seasons are fetched once, ever; this one once a day)."""
    import time
    for season in career_seasons(conn, player_id):
        key = f"shots:{player_id}:{season}"
        if offline() or _fresh(conn, key, season):
            continue
        ensure_shots(conn, player_id, season)
        time.sleep(pause)


MIN_SHOTS = 50          # fewer than this isn't a chart
COVERED = 0.85          # of his attempts that season; less and it isn't his season


def available(conn, player_id=None):
    """{player id: [seasons with a chart we can show]} from what's stored."""
    from engine import shotcharts
    have = shotcharts.counts(conn, player_id)
    try:
        fga = {(int(p), s): f or 0 for p, s, f in conn.execute(
            f"SELECT player_id, season, SUM(fga) FROM season_totals_all WHERE season >= ? {'' if player_id is None else 'AND player_id = ?'} "
            "GROUP BY player_id, season", (FIRST_SHOT_SEASON,) if player_id is None else (FIRST_SHOT_SEASON, int(player_id)))}
    except Exception:
        fga = {}
    out = {}
    for (pid, season), n in have.items():
        if (player_id is None or pid == player_id) and n >= MIN_SHOTS and n >= COVERED * fga.get((pid, season), 0):
            out.setdefault(pid, []).append(season)
    return {p: sorted(s) for p, s in out.items()}


def career_from(seasons, have):
    """The first season a career chart can start from, or None if there's a hole
    in it. seasons: every season he played since 1996-97; have: those stored.
    Seasons before ESPN's shots begin can be missing; the chart says so."""
    if not have:
        return None
    return have[0] if all(s in have for s in seasons if s >= have[0]) else None


CAREER_COLUMNS = ["season", *ZONE_KEY, "shot_type", "loc_x", "loc_y", "made"]


def load_career(conn, player_id):
    """All of a player's stored seasons together; each shot keeps its own
    season's league average, so 'vs league' stays era-fair. Read in one go:
    `load` season by season took a second for a long career."""
    from engine import shotcharts
    from engine.frames import cached
    try:
        zones = cached(conn, "zone_averages", ["zone_averages"], lambda: pd.read_sql("SELECT * FROM zone_averages", conn))
    except Exception:
        raise NoShots("career")
    try:
        nba = pd.read_sql(f"SELECT {', '.join(CAREER_COLUMNS)} FROM shots WHERE player_id = ?", conn, params=(player_id,))
    except Exception:
        nba = pd.DataFrame(columns=CAREER_COLUMNS)
    have, espn = nba["season"].value_counts(), shotcharts.stored(conn, player_id)
    seasons = career_seasons(conn, player_id)
    # NBA.com's own chart, unless ESPN's has more of his games by now (as in `load`)
    better = [(y, espn[y]) for y in seasons if y in espn and len(espn[y]) and len(espn[y]) > have.get(y, 0) * 1.02]
    parts = [nba[nba["season"].isin(set(seasons) - {y for y, _ in better})]]
    if better:
        parts.append(shotcharts.frame(player_id, better)[CAREER_COLUMNS])
    parts = [p for p in parts if len(p)]
    if not parts:
        raise NoShots("career")
    shots = pd.concat(parts, ignore_index=True).sort_values("season", kind="stable")
    shots["value"] = np.where(shots["shot_type"].str.startswith("3"), 3, 2)
    shots["pts"] = shots["made"].astype(int) * shots["value"]
    zones["lg_pct"] = zones["fgm"] / zones["fga"].where(zones["fga"] > 0)
    shots = shots.merge(zones[["season", *ZONE_KEY, "lg_pct"]], on=["season", *ZONE_KEY], how="left")
    shots["xpts"] = shots["lg_pct"].fillna(0) * shots["value"]
    return shots


def _regular(conn, player_id, season):
    """Whether he shot enough that season for its absence to matter."""
    try:
        row = conn.execute("SELECT SUM(fga) FROM season_totals_all WHERE player_id = ? AND season = ?",
                           (player_id, season)).fetchone()
    except Exception:
        return True
    return row[0] is None or row[0] >= 2 * MIN_SHOTS


def _hex_axes(shots, radius):
    """Axial hex coordinates (q, r) of each shot, as two arrays: the same grid
    court_hexes uses."""
    x, y = shots["loc_x"].to_numpy(float), shots["loc_y"].to_numpy(float)
    qf, rf = (math.sqrt(3) / 3 * x - y / 3) / radius, (2 / 3 * y) / radius
    cy = -qf - rf
    rx, ry, rz = np.rint(qf), np.rint(cy), np.rint(rf)
    dx, dy, dz = np.abs(rx - qf), np.abs(ry - cy), np.abs(rz - rf)
    move_x = (dx > dy) & (dx > dz)
    return (np.where(move_x, -ry - rz, rx).astype(int), np.where(~move_x & (dy <= dz), -rx - ry, rz).astype(int))


def compare_hexes(a, b, radius=HEX_RADIUS, min_shots=20, prior=15):
    """Two players' shots on one shared hex grid. Each hex: center (x, y), each
    one's attempts, share of his own attempts, points per shot; "more" = share
    gap (a minus b), "better" = points-per-shot gap (a minus b) when both took
    min_shots there, shrunk toward even by prior shots' worth."""
    out = {}
    for side, shots in (("a", a), ("b", b)):
        s = shots[shots["loc_y"] <= COURT_MAX_Y]
        q, r = _hex_axes(s, radius)
        spots, first, which = np.unique(q * 10_000 + r, return_index=True, return_inverse=True)
        fga, pts = np.bincount(which), np.bincount(which, weights=s["pts"].to_numpy(float))
        for i in np.argsort(first):             # in the order they first come up
            h = out.setdefault((int(q[first[i]]), int(r[first[i]])), {"a_fga": 0, "b_fga": 0, "a_pts": 0.0, "b_pts": 0.0})
            h[f"{side}_fga"], h[f"{side}_pts"] = int(fga[i]), float(pts[i])
        for h in out.values():
            h[f"{side}_total"] = len(s)
    hexes = []
    for (hq, hr), h in out.items():
        sa = h["a_fga"] / h["a_total"] if h.get("a_total") else 0.0
        sb = h["b_fga"] / h["b_total"] if h.get("b_total") else 0.0
        if h["a_fga"] + h["b_fga"] < 3:
            continue
        ppa = h["a_pts"] / h["a_fga"] if h["a_fga"] else None
        ppb = h["b_pts"] / h["b_fga"] if h["b_fga"] else None
        better = None
        n = min(h["a_fga"], h["b_fga"])
        if n >= min_shots:
            better = (ppa - ppb) * n / (n + prior)
        hexes.append({"x": round(radius * math.sqrt(3) * (hq + hr / 2), 1),
                      "y": round(radius * 1.5 * hr, 1),
                      "a_fga": h["a_fga"], "b_fga": h["b_fga"],
                      "a_share": round(sa, 4), "b_share": round(sb, 4),
                      "a_pps": None if ppa is None else round(ppa, 2),
                      "b_pps": None if ppb is None else round(ppb, 2),
                      "more": round(sa - sb, 4),
                      "better": None if better is None else round(better, 3)})
    return hexes


SPOT_SIDES = {"Left Side(L)": "left", "Left Side Center(LC)": "left wing", "Center(C)": "middle",
              "Right Side Center(RC)": "right wing", "Right Side(R)": "right"}


def spot_name(zone_basic, zone_area):
    """'left wing three', 'right baseline mid-range', 'restricted area'..."""
    side = SPOT_SIDES.get(zone_area, "")
    if zone_basic == "Restricted Area":
        return "the restricted area"
    if zone_basic == "In The Paint (Non-RA)":
        return "the paint" if side in ("middle", "") else f"the {side} side of the paint"
    if zone_basic == "Mid-Range":
        side = {"left": "left baseline", "right": "right baseline", "middle": "top of the key"}.get(side, side)
        return f"the {side} mid-range"
    if zone_basic in ("Left Corner 3", "Right Corner 3"):
        return f"the {zone_basic.split()[0].lower()} corner three"
    if zone_basic == "Above the Break 3":
        return "the top of the key three" if side == "middle" else f"the {side} three"
    return zone_basic.lower()


def compare_spots(a, b, min_shots=40):
    """Per court spot (zone x side): each one's share of shots and points per
    shot, and the gaps (a minus b)."""
    rows = []
    for key, grp in pd.concat([a.assign(_who="a"), b.assign(_who="b")]).groupby(["zone_basic", "zone_area"]):
        if key[0] == "Backcourt" or key[1] == "Back Court(BC)":
            continue
        ga, gb = grp[grp["_who"] == "a"], grp[grp["_who"] == "b"]
        sa, sb = len(ga) / len(a), len(gb) / len(b)
        ok = len(ga) >= min_shots and len(gb) >= min_shots
        rows.append({"spot": spot_name(*key), "a_fga": len(ga), "b_fga": len(gb),
                     "a_share": sa, "b_share": sb, "more": sa - sb,
                     "a_pps": ga["pts"].mean() if len(ga) else None,
                     "b_pps": gb["pts"].mean() if len(gb) else None,
                     "better": (ga["pts"].mean() - gb["pts"].mean()) if ok else None})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- shot comparison tool

AREA_PHRASE = {"At the rim": "shots at the rim", "Rest of the paint": "short paint shots",
               "Mid-range": "mid-range shots", "Corner 3": "corner threes",
               "Above-the-break 3": "above-the-break threes"}


def _surname(name):
    parts = [w for w in name.split() if w.rstrip(".") not in ("Jr", "Sr", "II", "III", "IV")]
    return parts[-1] if parts else name


def shooting_splits(conn, player_id, season=None, since=None):
    """Attempts a game (FGA, 3PA, FTA) and splits (FG%, 3P%, FT%, true
    shooting) from his game logs: one season, or every season since shot
    charts began (1996-97), or `since`, when season is None."""
    if season and not since:
        where, args = "season_id = ?", [int("2" + season[:4])]
    else:
        where, args = "season_id >= ?", [int("2" + (since or FIRST_SHOT_SEASON)[:4])]
    row = conn.execute("SELECT COUNT(*), SUM(fgm), SUM(fga), SUM(fg3m), SUM(fg3a), SUM(ftm), SUM(fta), SUM(pts) "
                       f"FROM games WHERE player_id = ? AND {where}", [player_id, *args]).fetchone()
    gp, fgm, fga, fg3m, fg3a, ftm, fta, pts = row
    if not gp or not fga:
        return None
    ratio = lambda a, b: round(a / b, 3) if b else None
    return {"gp": gp, "fga": round(fga / gp, 1), "fg3a": round((fg3a or 0) / gp, 1), "fta": round((fta or 0) / gp, 1),
            "fg_pct": ratio(fgm, fga), "fg3_pct": ratio(fg3m, fg3a), "ft_pct": ratio(ftm, fta),
            "ts_pct": ratio(pts, 2 * (fga + 0.44 * (fta or 0))), "ppg": round(pts / gp, 1)}


def _load_side(conn, player_id, season):
    """His shots for one season (fetched once for past seasons, daily for this
    one) or his career since 1996-97 (one call per season not stored yet)."""
    if season:
        ensure_shots(conn, player_id, season)
        shots, _ = load(conn, player_id, season)
    else:
        ensure_career(conn, player_id)
        shots = load_career(conn, player_id)
    return shots


def compare(conn, a, b):
    """Two players' shooting side by side. a and b: (player dict, season or
    None for career). Returns what the shot-comparison view draws: each
    player's splits, five zones (share of shots, FG%, points per shot), the
    hex map of who shoots more where, the hex map of who scores more per shot
    where (spots both used enough), and a short summary."""
    sides, since = [], {}
    for player, season in (a, b):
        name = player["full_name"]
        if not season:
            ensure_career(conn, player["id"])
            played = [s for s in career_seasons(conn, player["id"]) if _regular(conn, player["id"], s)]
            have = available(conn, player["id"]).get(player["id"], [])
            since[player["id"]] = career_from(played, have)
            if since[player["id"]] is None:
                raise NoShots(f"{name}'s whole career", have)
        try:
            shots = _load_side(conn, player["id"], season)
        except NoShots:
            shots = []
        if len(shots) < MIN_SHOTS:
            raise NoShots(f"{name} in {season}" if season else f"{name}'s career",
                          available(conn, player["id"]).get(player["id"], []))
        if not season:
            shots = shots[shots["season"] >= since[player["id"]]]
        sides.append((player, season, shots))
    (pa, sa_, A), (pb, sb_, B) = sides
    la, lb = _surname(pa["full_name"]), _surname(pb["full_name"])
    if la == lb:
        la, lb = pa["full_name"], pb["full_name"]
    aa, bb = by_area(A), by_area(B)
    areas = []
    for x, y in zip(aa.itertuples(), bb.itertuples()):
        areas.append({"area": x.area, "a_share": round(float(x.share), 3), "b_share": round(float(y.share), 3),
                      "a_fg": None if x.fga < 15 else round(float(x.fg_pct), 3),
                      "b_fg": None if y.fga < 15 else round(float(y.fg_pct), 3),
                      "a_pps": None if x.fga < 15 else round(float(x.pps), 2),
                      "b_pps": None if y.fga < 15 else round(float(y.pps), 2),
                      "a_fga": int(x.fga), "b_fga": int(y.fga)})
    pa_pps, pb_pps = float(A["pts"].mean()), float(B["pts"].mean())
    # the summary: where each shoots more, where each scores more, overall
    bits = []
    for r in sorted(areas, key=lambda r: -abs(r["a_share"] - r["b_share"]))[:2]:
        if abs(r["a_share"] - r["b_share"]) < 0.03:
            continue
        more, less = (la, lb) if r["a_share"] > r["b_share"] else (lb, la)
        hi, lo = max(r["a_share"], r["b_share"]), min(r["a_share"], r["b_share"])
        bits.append(f"{more} takes more {AREA_PHRASE[r['area']]}, {hi:.0%} of his shots to {lo:.0%}")
    rated = [r for r in areas if r["a_pps"] is not None and r["b_pps"] is not None]
    edge = max(rated, key=lambda r: abs(r["a_pps"] - r["b_pps"]), default=None)
    text = ("; ".join(bits) + ". " if bits else "They pick their spots alike. ")
    if edge and abs(edge["a_pps"] - edge["b_pps"]) >= 0.05:
        who = la if edge["a_pps"] > edge["b_pps"] else lb
        text += (f"The biggest scoring gap is {AREA_PHRASE[edge['area']]}: {who} gets "
                 f"{max(edge['a_pps'], edge['b_pps']):.2f} points a shot to {min(edge['a_pps'], edge['b_pps']):.2f}. ")
    text = (text[0].upper() + text[1:]).strip()       # the players' overall points per shot are shown on their own
    def label(p, s):
        if s:
            return s
        first = career_seasons(conn, p["id"])[0]
        return "career" if first == since[p["id"]] and first > FIRST_SHOT_SEASON else f"career since {since[p['id']]}"
    big = 32
    return {
        "type": "shot_compare",
        "players": [{"id": pa["id"], "name": pa["full_name"], "short": la, "season": sa_, "label": label(pa, sa_),
                     "shots": len(A), "pps": round(pa_pps, 2), "splits": shooting_splits(conn, pa["id"], sa_, since.get(pa["id"]) if not sa_ else None)},
                    {"id": pb["id"], "name": pb["full_name"], "short": lb, "season": sb_, "label": label(pb, sb_),
                     "shots": len(B), "pps": round(pb_pps, 2), "splits": shooting_splits(conn, pb["id"], sb_, since.get(pb["id"]) if not sb_ else None)}],
        "areas": areas, "text": text,
        "radius": HEX_RADIUS, "hexes": compare_hexes(A, B, min_shots=8 if (sa_ and sb_) else 20),
        "better": {"radius": big, "hexes": [h for h in compare_hexes(A, B, radius=big, min_shots=12 if (sa_ and sb_) else 30)
                                           if h["better"] is not None]},
    }


def shot_players(conn):
    """Everyone the tool's picker offers, active players first:
    [[id, name, first season, last season, active, seasons, career]].

    Where NBA.com can be asked for a missing chart, that's everyone since charts
    began, and seasons is None (any of them). On a cloud server it's only the
    players and seasons stored, so nothing offered comes back empty."""
    from engine import roster
    rows = conn.execute("SELECT player_id, MIN(season_id), MAX(season_id) FROM games "
                        "WHERE season_id >= ? GROUP BY player_id", (int("2" + FIRST_SHOT_SEASON[:4]),)).fetchall()
    span = {pid: (lo, hi) for pid, lo, hi in rows}
    lab = lambda sid: f"{int(str(sid)[1:])}-{str(int(str(sid)[1:]) + 1)[-2:]}"
    out = [[p["id"], p["full_name"], lab(span[p["id"]][0]), lab(span[p["id"]][1]), int(bool(p["is_active"])), None, 1]
           for p in roster.get_players() if p["id"] in span]
    if offline():
        have = available(conn)
        try:
            played = {}
            for pid, season in conn.execute("SELECT player_id, season FROM season_totals_all WHERE season >= ? "
                                            "GROUP BY player_id, season HAVING SUM(fga) >= ?", (FIRST_SHOT_SEASON, 2 * MIN_SHOTS)):
                played.setdefault(int(pid), []).append(season)
        except Exception:
            played = {}
        out = [[*r[:5], have[r[0]], int(career_from(played.get(r[0], []), have[r[0]]) is not None)]
               for r in out if r[0] in have]
    return sorted(out, key=lambda r: (-r[4], r[1]))
