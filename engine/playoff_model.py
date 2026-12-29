"""The model behind the power rankings (engine/power.py): how strong each team
should be in the playoffs, from what's known on a given day.

Three pieces, each measured the same way in every season since 1984-85:

    results      margin, record, honors, the team at full strength, how it does
                 against good teams, and MEMORY. Weights learned from who won
                 each playoff series.
    quality      one number for SPREAD, 17 team stats and MEMORY: the direction
                 in which teams differ most (a principal component). It never
                 sees who won, so it can't be fitted to luck.
    trust        how much to believe the gap between two teams. When the last
                 TRUST_YEARS postseasons surprised the model, every gap shrinks.
                 It changes how far apart teams are, never their order.

MEMORY is a second Elo rating, for the playoffs: it moves slowly and keeps most
of its value over the summer, so what a franchise has done lately in April still
counts. The idea and both settings are Neil Paine's (2026-27 NBA Elo forecast).

Everything is learned from earlier seasons only. Chosen after trying dozens of
models on the same 450 series since 1997, so its record there flatters it a
little; `log` keeps each week's rankings, with the previous model's and the
standings', to be compared on playoffs none of them has seen.
"""

import numpy as np
import pandas as pd

RESULTS = ["capped", "wp", "whole", "honors", "good", "memory"]
SPREAD = ["net", "capped", "wp", "adj", "whole", "honors", "tested", "stars", "form", "missed", "cold", "threes", "p3", "p2", "o2p",
          "shooting", "defense", "memory"]
KEEP, REGULAR_WEIGHT, K = 0.91, 0.59, 20.0      # of the playoff rating: kept over a summer; how much a regular-season game moves it
ELO_POINT = 28.0        # rating points per point of margin
RIDGE = 4.0             # games of zero added to each team's opponent-adjusted margin
GOOD = 0.55             # a good opponent: wins more than this
SHRINK = 10             # games of its overall margin mixed into its margin against them
TRUST_YEARS = 5
TOO_CLOSE = 0.60        # a tier ends where its first team would beat the next in more than this share of series, on a neutral court


# ---------------------------------------------------------------- what the season's schedule adds

def opponents(tg):
    """{team: (margin adjusted for opponents and home court, margin against good teams)}
    from one season's team-games up to a day."""
    net = tg.groupby("team")["margin"].mean()
    if "opp" not in tg:
        return {t: (m, m) for t, m in net.items()}
    h = tg[tg["home"]]
    names = sorted(set(tg["team"]) | set(tg["opp"]))
    at, n = {t: i for i, t in enumerate(names)}, np.arange(len(h))
    x = np.zeros((len(h), len(names) + 1))
    x[n, h["team"].map(at)], x[n, h["opp"].map(at)], x[:, -1] = 1, -1, 1
    pull = np.eye(len(names) + 1) * RIDGE
    pull[-1, -1] = 0
    fair = np.linalg.solve(x.T @ x + pull, x.T @ h["margin"].clip(-15, 15).to_numpy())
    wp = (tg["wl"] == "W").groupby(tg["team"]).mean()
    good = tg[tg["opp"].map(wp) > GOOD].groupby("team")["margin"].agg(["sum", "size"])
    return {t: (fair[at[t]], (good["sum"].get(t, 0) + SHRINK * net[t]) / (good["size"].get(t, 0) + SHRINK)) for t in net.index}


def memory(data, first, days):
    """{(season, team, day): the playoff rating} on each of `days` ("12-28", or
    None for the season's end). Every game counts, in order, by its margin."""
    from engine.power import _cut
    t = data["teams"]
    if "opp" not in t:
        return {}
    code = dict(zip(zip(t["y"], t["team"]), t["team_id"]))
    reg = t[t["home"] & (t["y"] >= first)][["y", "date", "team", "opp", "margin"]].assign(playoffs=False)
    p = data["playoffs"]
    pts = p[p["y"] >= first].groupby(["y", "game_id", "date", "team", "opp", "home"], as_index=False)["pts"].sum()
    pts = pts.merge(pts[["game_id", "team", "pts"]].rename(columns={"team": "opp", "pts": "other"}), on=["game_id", "opp"])
    post = pts[pts["home"]].assign(margin=lambda d: d["pts"] - d["other"], playoffs=True)[["y", "date", "team", "opp", "margin", "playoffs"]]
    games = pd.concat([reg, post]).sort_values(["date", "playoffs"], kind="stable")
    edge = reg.groupby("y")["margin"].mean()
    home = {y: ELO_POINT * np.mean([edge.get(y - k, edge.iloc[0]) for k in (1, 2)]) for y in edge.index}     # home court, from the last two seasons
    order = sorted(days, key=lambda d: _cut(first, d))
    rating, out, year, waiting = {}, {}, None, []

    def note(day):
        out.update({(year, k, day): (rating.get(i, 1500.0) - 1500) / ELO_POINT for (y, k), i in code.items() if y == year})
    for g in games.itertuples(index=False):
        if g.y != year:
            for d in waiting:
                note(d)
            year, waiting = g.y, list(order)
            rating = {i: 1500 + KEEP * (r - 1500) for i, r in rating.items()}
        while waiting and (g.playoffs or g.date > _cut(year, waiting[0])):
            note(waiting.pop(0))
        a, b = code.get((g.y, g.team)), code.get((g.y, g.opp))
        gap = rating.get(a, 1500.0) + home.get(g.y, 0) - rating.get(b, 1500.0)
        won = g.margin > 0
        size = (abs(g.margin) + 3) ** 0.8 / (7.5 + 0.006 * (gap if won else -gap))
        move = K * (1 if g.playoffs else REGULAR_WEIGHT) * size * (won - 1 / (1 + 10 ** (-gap / 400)))
        rating[a], rating[b] = rating.get(a, 1500.0) + move, rating.get(b, 1500.0) - move
    for d in waiting:
        note(d)
    return out


def without(t):
    """The table with players who won't be back taken off every measure of results (power.teams `loss`)."""
    from engine.power import WINS_PER_POINT
    if "loss" not in t:
        return t
    return t.assign(wp=t["wp"] - t["loss"] * WINS_PER_POINT, **{c: t[c] - t["loss"] for c in ("capped", "net", "adj", "good") if c in t})


# ---------------------------------------------------------------- learning

def _sd(x):
    sd = x.std(0)
    return np.where(sd == 0, 1.0, sd)


def fit(t, s):
    """Learn from the seasons in `t` and the series in `s`."""
    from engine.power import _logit, _pairs
    pairs, d = _pairs(t, s, RESULTS)
    won, sd = pairs["won"].to_numpy(float), _sd(d.to_numpy(float))
    m = {"results": _logit(d.to_numpy(float) / sd, won)[:-1] / sd[:-1]}
    x = t[SPREAD].to_numpy(float)
    m["mean"], m["sd"] = x.mean(0), _sd(x)
    axis = np.linalg.svd((x - m["mean"]) / m["sd"], full_matrices=False)[2][0]
    m["quality"] = axis * (1 if axis[SPREAD.index("wp")] >= 0 else -1)
    parts = _parts(t, m)
    m["center"], m["scale"] = parts.mean(0), _sd(parts)
    m["gap"], m["home"] = 1.0, 0.0
    a, h = _series(t.assign(score=score(t, m)), s)
    sd = _sd(np.column_stack([a, h]))
    m["gap"], m["home"] = _logit(np.column_stack([a, h]) / sd, won) / sd
    return m


def _parts(t, m):
    return np.column_stack([t[RESULTS].to_numpy(float) @ m["results"], (t[SPREAD].to_numpy(float) - m["mean"]) / m["sd"] @ m["quality"]])


def score(t, m):
    """Each team's strength: the difference between two is the log odds of a series on a neutral court."""
    return ((_parts(t, m) - m["center"]) / m["scale"]).sum(1) * m["gap"]


def _series(t, s):
    from engine.power import _pairs
    d = _pairs(t, s, ["score"])[1]
    return d["score"].to_numpy(float), d["home"].to_numpy(float)


def blind(t, s, since):
    """Every series from `since` on, called from the seasons before it:
    a frame of y, won and `lean`, the log odds before trust."""
    from engine.power import _pairs
    out = []
    for y in sorted(k for k in set(t["y"]) if k >= since):
        past, now = t[t["y"] < y], t[t["y"] == y]
        if past["y"].nunique() < 5 or not (s["y"] == y).any():
            continue
        m = fit(past, s[s["y"] < y])
        pairs, _ = _pairs(now, s[s["y"] == y], ["wp"])
        gap, home = _series(now.assign(score=score(now, m)), s[s["y"] == y])
        out.append(pd.DataFrame({"y": y, "won": pairs["won"].to_numpy(bool), "lean": gap + home * m["home"]}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["y", "won", "lean"])


def trust(called, year):
    """What to multiply every gap by in `year`, from how the last few postseasons went against the calls."""
    q = called[(called["y"] < year) & (called["y"] >= year - TRUST_YEARS)]
    if len(q) < 40:
        return 1.0
    right = q["lean"].to_numpy(float) * np.where(q["won"], 1, -1)
    return float(min(np.linspace(0.4, 1.3, 37), key=lambda k: np.log1p(np.exp(-k * right)).sum() + 4 * (k - 1) ** 2))


def record(called, since):
    """{series, right, sure, lately: the same for the last ten postseasons}: `sure` is how many it expected to get right."""
    def of(q):
        p = 1 / (1 + np.exp(-np.abs(q["lean"] * q["y"].map(lambda y: trust(called, y)))))
        return {"series": len(q), "right": int(((q["lean"] > 0) == q["won"]).sum()), "sure": round(float(p.sum()))}
    q = called[called["y"] >= since]
    return {**of(q), "lately": of(q[q["y"] > q["y"].max() - 10])}


def tiers(scores):
    """Tier numbers for scores sorted from the best (trust included): a new one starts
    where the first team of the last would be more than a slight favorite."""
    out, top, n = [], None, 0
    for x in scores:
        if top is None or 1 / (1 + np.exp(x - top)) > TOO_CLOSE:
            top, n = x, n + 1
        out.append(n)
    return out


# ---------------------------------------------------------------- keeping score

LOG = "CREATE TABLE IF NOT EXISTS power_log (day TEXT, model TEXT, team TEXT, place INTEGER, score REAL, PRIMARY KEY (day, model, team))"


def log(conn, day, rankings, every=6):
    """Keep this week's rankings, by model: {model: {team: score}}. Returns whether it was time."""
    conn.execute(LOG)
    last = conn.execute("SELECT MAX(day) FROM power_log").fetchone()[0]
    if last and (pd.Timestamp(day) - pd.Timestamp(last)).days < every:
        return False
    for model, scores in rankings.items():
        best = sorted(scores, key=scores.get, reverse=True)
        conn.executemany("INSERT OR REPLACE INTO power_log VALUES (?, ?, ?, ?, ?)", [(day, model, t, i, round(float(scores[t]), 4)) for i, t in enumerate(best, 1)])
    conn.commit()
    return True
