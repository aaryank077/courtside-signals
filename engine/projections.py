"""The Projections tab: long-run questions about the league's history.

Three kinds, each with its own model and its own method steps:

- Careers: when will someone pass a career record (engine/record_horizon.py).
- Seasons: team records (82-0, 74 wins, 0-82, a sub-9-win season) from a
  simulated league (engine/team_seasons.py), and a 50-point scoring average
  (engine/rare_events.py).
- Nights: another 100-point game (engine/rare_events.py).

Results are slow to compute (a minute or two in all), so each is stored in the
projections_cache table and recomputed once a day.
"""

import json
import math
from datetime import date

import pandas as pd

from engine.vocab import CURRENT_SEASON

NOW = int(CURRENT_SEASON[:4])
MILESTONES = (2035, 2050, 2100)

CAREER_RECORDS = [  # stat, noun
    ("pts", "points"), ("ast", "assists"), ("reb", "rebounds"),
    ("stl", "steals"), ("blk", "blocks"), ("fg3m", "threes"),
]
TEAM_ITEMS = ["perfect", "wins74", "winless", "worst"]
OTHER_ITEMS = ["game100", "ppg50"]

CREATE = "CREATE TABLE IF NOT EXISTS projections_cache (key TEXT PRIMARY KEY, day TEXT, body TEXT)"


# ------------------------------------------------------------------ cache

CACHE_VERSION = 16  # bump when an item gains fields, so today's cached copy is rebuilt


def _cached(conn, key, build):
    key = f"{key}@v{CACHE_VERSION}"
    conn.execute(CREATE)
    row = conn.execute("SELECT day, body FROM projections_cache WHERE key = ?", (key,)).fetchone()
    today = date.today().isoformat()
    if row and row[0] == today:
        return json.loads(row[1])
    body = build()
    conn.execute("INSERT OR REPLACE INTO projections_cache VALUES (?, ?, ?)",
                 (key, today, json.dumps(body, default=_json_default)))
    conn.commit()
    return body


def _json_default(o):
    if hasattr(o, "item"):
        return o.item()
    raise TypeError(type(o))


def _clean(x):
    """inf -> None so the result is valid JSON."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


# ------------------------------------------------------------------ wording

def when_text(years):
    """'Around 2052', 'Not this century', 'About once every 160,000 years'."""
    if years is None or not math.isfinite(years):
        return "Not this century"
    if years < 100:
        return f"Around {NOW + years:.0f}"
    if years < 1000:
        return f"Not for centuries: about {round(years, -1):,.0f} years"
    return f"About once every {_round_big(years / math.log(2))} years"


def _round_big(x):
    digits = max(0, int(math.log10(x)) - 1)
    return f"{round(x, -digits):,.0f}"


def chance_curve(p_season):
    """Share of futures where it has happened by each year, through 2100 (none if
    it stays near zero)."""
    if 1 - (1 - p_season) ** (2100 - NOW) < 0.02:
        return None
    return [{"year": y, "p_broken": round(1 - (1 - p_season) ** (y - NOW), 3)} for y in range(NOW, 2101, 2)]


def chances(p_season):
    from engine.rare_events import chance_within
    return {str(y): chance_within(p_season, y - NOW) for y in MILESTONES}


def _pct(p):
    if p >= 0.995:
        return "over 99%"
    if p >= 0.01:
        return f"{p:.0%}"
    if p >= 0.001:
        return f"{p:.1%}"
    return "under 0.1%"


# ------------------------------------------------------------------ careers

def career_item(conn, stat, noun):
    from engine import careers, history as H, record_horizon as RH
    from engine.handlers import _horizon_method, ensure_all_time_leaders
    ensure_all_time_leaders(conn)
    board = pd.read_sql("SELECT * FROM all_time_leaders WHERE stat = ? ORDER BY rank", conn, params=[stat])
    if board.empty:
        return None
    holder = board.iloc[0]
    totals = careers.load(conn)
    _, seasons = H.load(conn)
    r = RH.horizon(totals, seasons, stat, float(holder["value"]), holder_id=int(holder["player_id"]),
                   births=careers.births(conn))
    fmt = lambda v: f"{int(v):,}"
    med = r["median_years"]
    by = {str(y): next((c["p_broken"] for c in r["curve"] if c["year"] >= y), r["curve"][-1]["p_broken"])
          for y in MILESTONES}
    line = []
    if math.isfinite(r["classes_per_career"]):
        line.append(f"A career that big comes from about one in {r['classes_per_career']:.0f} rookie classes.")
    actives = {k: v for k, v in r["sources"].items() if k != "a player not in the league yet"}
    if actives:
        line.append(f"Someone already in the league gets there first in {sum(actives.values()):.0%} of "
                    f"simulated futures.")
    else:
        line.append("In the simulations it falls to a player not in the league yet.")
    if r["holder_active"]:
        line.append(f"{holder['player_name']} is still adding to it.")
    from engine.handlers import chase_candidates
    try:
        rows, _ = chase_candidates(totals, seasons, careers.births(conn), stat, holder)
    except Exception:
        rows = []
    best = max(rows, key=lambda x: x["chance"], default=None)
    if best and best["chance"] < 1e-6:
        # below one in a million the chances are an extrapolated tail and their
        # order is noise; the honest pick is whoever's best case gets closest
        best = max(rows, key=lambda x: x["top_10pct_final"])
    usurper = ({"player": best["player"], "player_id": best["player_id"], "age": best["age"],
                "chance": best["chance"], "best_case": best["top_10pct_final"],
                "short": max(0, round(float(holder["value"]) - best["top_10pct_final"]))}
               if best else None)
    return {
        "id": f"career_{stat}", "group": "careers",
        "title": f"{holder['player_name']}'s {fmt(holder['value'])} {noun}",
        "question": f"When will someone pass {holder['player_name']}'s career {noun} record?",
        "player_id": int(holder["player_id"]),
        "when": when_text(med), "years": med, "chances": by, "summary": " ".join(line),
        "curve": [c for c in r["curve"] if c["year"] <= 2100][::2],
        "ask": f"How many years until the {noun} record is broken?",
        "method": _horizon_method(r, stat, noun, holder, fmt, NOW),
        "loose": stat == "fg3m",
        "usurper": usurper,
    }


# ------------------------------------------------------------------ team seasons

def _team_model(conn):
    from engine import team_seasons as T

    def build():
        games = T.load(conn)
        if games.empty:
            return None
        table = T.season_table(games)
        cal = T.calibrate(games)
        sim = T.simulate(cal)
        mw, lw = sim["max_wins"], sim["min_wins"]
        full = table[(table["season"] != CURRENT_SEASON)]
        best = full.sort_values(["wins", "net"], ascending=False).iloc[0]
        worst = full[full["games"] == 82].sort_values(["wins", "net"]).iloc[0]
        return {
            "cal": {k: v for k, v in cal.items() if k != "seasons"},
            "cal_window": f"{cal['seasons'][0]} to {cal['seasons'][-1]}",
            "cal_seasons": len(cal["seasons"]),
            "check": T.check(cal, sim, table), "sims": sim["n"],
            "p": {"perfect": sim["p_perfect"], "winless": sim["p_winless"],
                  "wins74": float((mw >= int(best["wins"]) + 1).mean()),
                  "wins70": float((mw >= 70).mean()),
                  "worst": float((lw <= int(worst["wins"]) - 1).mean())},
            "best": {"season": best["season"], "team": best["team"], "wins": int(best["wins"]),
                     "losses": int(best["losses"]), "net": float(best["net"])},
            "worst": {"season": worst["season"], "team": worst["team"], "wins": int(worst["wins"]),
                      "losses": int(worst["losses"]), "net": float(worst["net"])},
            "top_net": float(full["net"].max()),
            "bottom_net": float(full[full["games"] >= 66]["net"].min()),
        }
    return _cached(conn, "team_model", build)


TEAM_TEXT = {
    "perfect": ("A perfect 82-0 season", "How likely is a team to go 82-0?"),
    "wins74": ("When will a team beat 73-9?", "When will a team beat 73-9?"),
    "winless": ("A winless 0-82 season", "How likely is a team to go 0-82?"),
    "worst": (None, "Will a team ever finish worse than 9-73?"),
}


def team_item(conn, kind):
    from engine import team_seasons as T
    m = _team_model(conn)
    if not m:
        return None
    p = m["p"][kind]
    b, w, cal = m["best"], m["worst"], m["cal"]
    years = T.years_to(p)
    title, ask = TEAM_TEXT[kind]
    if kind == "wins74":
        summary = (f"The best record ever is {b['wins']}-{b['losses']}, by {b['team']} in {b['season']}. "
                   f"In the simulated league some team wins {b['wins'] + 1}+ in {_pct(p)} of seasons; "
                   f"70+ wins happens in {_pct(m['p']['wins70'])}.")
    elif kind == "worst":
        title = f"When will a team finish worse than {w['wins']}-{w['losses']}?"
        summary = (f"The worst 82-game record is {w['wins']}-{w['losses']}, by {w['team']} in {w['season']}. "
                   f"A team finishes with {w['wins'] - 1} or fewer wins in {_pct(p)} of simulated seasons.")
    elif kind == "perfect":
        summary = (f"Even a team as strong as the best ever, at +{m['top_net']:.1f} points a game, loses "
                   f"plenty: one game in {1 / (1 - _win_p(m['top_net'], cal)):.0f} against an average "
                   f"team. Winning all 82 needs that luck every night: about 1 in "
                   f"{_round_big(1 / p)} seasons.")
    else:
        summary = (f"Even the worst team ever, at {m['bottom_net']:.1f} points a game, wins about one game in "
                   f"{1 / _win_p(m['bottom_net'], cal):.0f} against an average team. Losing all 82: "
                   f"about 1 in {_round_big(1 / p)} seasons.")
    return {
        "id": f"team_{kind}", "group": "seasons", "title": title, "question": ask,
        "when": when_text(years), "years": years, "chances": chances(p), "summary": summary,
        "per_season": p, "curve": chance_curve(p), "ask": ask, "method": team_method(m, kind),
    }


def _win_p(net, cal):
    from engine.team_seasons import _norm_cdf
    return float(_norm_cdf(net / cal["noise"]))


def team_method(m, kind):
    cal, p = m["cal"], m["p"][kind]
    check = "; ".join(f"{c['what']}: {c['actual']} actual vs {c['model']} expected" for c in m["check"])
    target = {"perfect": "a team winning all 82", "winless": "a team losing all 82",
              "wins74": f"a team winning {m['best']['wins'] + 1} or more",
              "worst": f"a team winning {m['worst']['wins'] - 1} or fewer"}[kind]
    exact = kind in ("perfect", "winless")
    return [
        {"title": "Rate every team by its scoring margin",
         "text": (f"A team's strength is its average margin per game. From every game of the last "
                  f"{m['cal_seasons']} full seasons ({m['cal_window']}, {cal['games']:,} games): home "
                  f"teams win by {cal['home_edge']:.1f} points more than the strength gap predicts, and a "
                  f"single game's margin varies around that by {cal['noise']:.1f} points (one standard "
                  f"deviation).")},
        {"title": "Measure how unequal the league is",
         "text": (f"Team margins in that span spread {cal['observed_spread']:.1f} points around zero. Part of "
                  f"that is luck over 82 games; taking it out leaves a true spread of "
                  f"{cal['spread']:.1f} points, which is what the simulated league uses.")},
        {"title": f"Simulate {m['sims']:,} seasons",
         "text": ("Each season draws 30 team strengths from that spread and gives every team 82 games, half "
                  "at home, against random opponents. A game is won with the chance that a normal margin "
                  "(strength gap plus home edge, with the game-to-game spread above) comes out positive.")},
        {"title": "Count the outcome",
         "text": ((f"{target.capitalize()} is too rare to ever show up by playing games, so for every simulated "
                   f"team the model multiplies its chances of winning (or losing) each of its 82 games, then "
                   f"combines all 30 teams: {target} happens in about 1 in {_round_big(1 / p)} seasons.")
                  if exact else
                  f"The games are played out; {target} happens in {_pct(p)} of simulated seasons.")},
        {"title": "Check it against history",
         "text": (f"Over the 82-game seasons in that span, the model's expected counts match what happened: "
                  f"{check}.")},
        {"title": "What it assumes",
         "text": ("Today's competitive balance holds: 30 teams, 82 games, the same spread of strength. A "
                  "league with a super-team every few years (fatter tails than a bell curve) would make the "
                  "extremes more common; this model can't see that coming.")},
    ]


# ------------------------------------------------------------------ nights and averages

def _rare_method(r, what, unit, records):
    b = r["backtest"]
    shape = (f"a power law (each doubling of the total leaves about {2 ** -r['alpha']:.2%} as many)"
             if r["kind"] == "power" else
             f"an exponential (each extra {r['beta']:.1f} {unit} leaves about 37% as many)")
    return [
        {"title": "Take today's league",
         "text": (f"The window is the last {r['seasons']} full seasons ({r['window']}), because big "
                  f"performances have been getting more common and older seasons understate them. In that "
                  f"window there were {r['count']} {what} of {r['u']:g}+ {unit}, about {r['rate']:.1f} a season; "
                  f"the biggest was {r['best']:.1f}.")},
        {"title": "Fit the shape above the bar",
         "text": (f"Above {r['u']:g}, the performances thin out like {shape}. The model fits both a power law "
                  f"and an exponential and keeps whichever better reproduces the ranks of the real ones.")},
        {"title": f"Read off {records}",
         "text": (f"Of performances above {r['u']:g}, the share expected to reach {r['target']:g} is 1 in "
                  f"{_round_big(1 / r['p_cond'])}. At {r['rate']:.1f} a season, that's a "
                  f"{_pct(r['per_season'])} chance in any one season; the median wait is "
                  f"{r['years']:,.0f} years.")},
        {"title": "Back-test it",
         "text": ((f"Fitted on {b['early']} alone, the same method expected {b['expected']:.1f} performances of "
                   f"{b['level']:.0f}+ in {b['late']}; there were {b['actual']}. Of {r['tried']} window and "
                   f"cutoff choices tried, this one back-tested best.") if b else "No back-test was possible.")},
        {"title": "How sure is it?",
         "text": (f"Not very: the other window and cutoff choices give waits from {r['range_years'][0]:,.0f} to "
                  f"{r['range_years'][1]:,.0f} years, and the other shape ({r['other']}) gives "
                  f"{r['years_other']:,.0f}. The tail of a distribution is the hardest part to measure, and "
                  f"this question lives far out in it. It also assumes today's rates hold.")},
    ]


def game100_item(conn):
    from engine import rare_events as R

    def build():
        g = pd.read_sql("SELECT season, pts FROM league_games WHERE pts >= 40", conn)
        full = sorted(s for s in g["season"].unique() if s != CURRENT_SEASON)
        return R.project_auto(g["pts"], g["season"], full, (45, 50, 55), 100)
    r = _cached(conn, "game100", build)
    return {
        "id": "game100", "group": "nights", "title": "Another 100-point game",
        "question": "Will anyone score 100 points in a game again?",
        "when": when_text(r["years"]), "years": r["years"], "chances": chances(r["per_season"]),
        "summary": (f"Wilt Chamberlain's 100 in 1962 still stands; the closest since is {r['best']:.0f}. "
                    f"Today's league produces about {r['rate']:.0f} games of {r['u']}+ a season. Other "
                    f"reasonable fits put the wait anywhere from {r['range_years'][0]:,.0f} to "
                    f"{r['range_years'][1]:,.0f} years."),
        "ask": "Will anyone score 100 points in a game again?", "curve": chance_curve(r["per_season"]),
        "method": _rare_method(r, "games", "points", "100 points"),
        "player_id": 76375,
    }


def ppg50_item(conn):
    from engine import rare_events as R

    def build():
        t = pd.read_sql("SELECT season, pts * 1.0 / gp AS ppg FROM season_totals_all WHERE gp >= 58", conn)
        full = sorted(s for s in t["season"].unique() if s != CURRENT_SEASON)
        return R.project_auto(t["ppg"], t["season"], full, (26, 28, 30), 50.4, windows=(10, 15, 20))
    r = _cached(conn, "ppg50", build)
    return {
        "id": "ppg50", "group": "seasons", "title": "A 50-point scoring average",
        "question": "Will anyone average 50 points a game again?",
        "when": when_text(r["years"]), "years": r["years"], "chances": chances(r["per_season"]),
        "summary": (f"Wilt averaged 50.4 in 1961-62. The best in today's league is {r['best']:.1f}. About "
                    f"{r['rate']:.1f} qualified players a season average {r['u']}+."),
        "ask": "Will anyone average 50 points a game again?", "curve": chance_curve(r["per_season"]),
        "method": _rare_method(r, "qualified seasons", "points a game", "a 50.4 average"),
        "player_id": 76375,
    }


# ------------------------------------------------------------------ all

GROUPS = [
    {"id": "careers", "title": "Careers",
     "blurb": "Career records are the slowest to fall: they need a rare talent who also lasts. When does "
              "the league produce the next one?"},
    {"id": "seasons", "title": "Seasons",
     "blurb": "One team, one year. How far can a season stretch in a league this balanced?"},
    {"id": "nights", "title": "Nights",
     "blurb": "A single game is the easiest record to reach and the hardest to predict."},
]


def item(conn, key):
    if key.startswith("career_"):
        stat = key[len("career_"):]
        noun = dict(CAREER_RECORDS)[stat]
        return _cached(conn, key, lambda: _clean(career_item(conn, stat, noun)))
    if key.startswith("team_"):
        return _clean(team_item(conn, key[len("team_"):]))
    if key == "game100":
        return _clean(game100_item(conn))
    if key == "ppg50":
        return _clean(ppg50_item(conn))
    raise KeyError(key)


KEYS = ([f"career_{s}" for s, _ in CAREER_RECORDS] + [f"team_{k}" for k in TEAM_ITEMS]
        + ["ppg50", "game100"])


def this_season(conn, key):
    """Season wins and the award rankings, worked out once a day; the power rankings, once a week."""
    from engine import award_race, dbsync, power, season_wins
    if key == "power":
        conn.execute(CREATE)
        row = conn.execute("SELECT body FROM projections_cache WHERE key = ?", (f"power@v{CACHE_VERSION}",)).fetchone()
        have = json.loads(row[0]) if row else None
        # a server given its database waits for the daily job, which does the work
        if have and (dbsync.URL or (power.mondays(conn) or [None])[-1] == have.get("monday")):
            return have
        body = _clean(power.build(conn))
        conn.execute("INSERT OR REPLACE INTO projections_cache VALUES (?, ?, ?)", (f"power@v{CACHE_VERSION}", date.today().isoformat(), json.dumps(body, default=_json_default)))
        conn.commit()
        return body
    make = {"wins": season_wins.outlook, "awards": award_race.build}[key]
    return _cached(conn, key, lambda: _clean(make(conn)))


def build(conn, progress=None):
    out = []
    for key in KEYS:
        try:
            it = item(conn, key)
        except Exception as e:  # one failed model shouldn't sink the page
            if progress:
                progress(f"{key}: {e}")
            it = None
        if it:
            out.append(it)
    try:
        from engine import upcoming
        upcoming.refresh(conn)
        soon = upcoming.build(conn)
    except Exception as e:
        if progress:
            progress(f"upcoming: {e}")
        soon = {"as_of": None, "items": []}
    # this season: record chases and young players' trajectories (engine/contemporary.py)
    chases, young = [], []
    try:
        from engine import contemporary
        chases = contemporary.chases(conn)
        young = contemporary.trajectories(conn)
    except Exception as e:
        if progress:
            progress(f"contemporary: {e}")
    season = {}
    for key in ("wins", "awards", "power"):
        try:
            season[key] = this_season(conn, key)
        except Exception as e:
            season[key] = None
            if progress:
                progress(f"{key}: {e}")
    return {**season, "groups": GROUPS, "items": out, "upcoming": _clean(soon), "chases": _clean(chases),
            "young": _clean(young), "as_of": date.today().isoformat()}
