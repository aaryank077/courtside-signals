"""How long until something that has happened once (or never) happens again?

For single-game and single-season records (a 100-point game, a 50-point
scoring average): take today's league (the last N full seasons), count how
often it clears a high bar (50-point games, 30-point averages), and fit the
shape of everything above that bar. Two shapes are fitted:

- a power law (big performances thin out by a constant factor each time the
  total doubles), and
- an exponential (they thin out by a constant factor for each extra point).

Whichever reproduces the ranks of the observed performances better is used;
the other is reported as the alternative, because for something as far out as
100 points the two can differ by a factor of ten. The fit is also back-tested:
fitted on the earlier half of the window, does it predict how many very big
performances the later half had?
"""

import math

import numpy as np


def _fits(x, u):
    x = np.sort(np.asarray(x, dtype=float))[::-1]
    alpha = 1.0 / np.mean(np.log(x / u))
    beta = float(np.mean(x - u))
    ranks = np.arange(1, len(x) + 1)
    n = len(x)
    err_pow = np.mean((np.log(n * (x / u) ** -alpha) - np.log(ranks)) ** 2)
    err_exp = np.mean((np.log(n * np.exp(-(x - u) / beta)) - np.log(ranks)) ** 2)
    return float(alpha), beta, ("power" if err_pow <= err_exp else "exp")


def _cond(target, u, alpha, beta, kind):
    """P(value >= target | value >= u)."""
    return (target / u) ** -alpha if kind == "power" else math.exp(-(target - u) / beta)


def project(values, seasons_of_values, window, u, target):
    """values: performances >= u; seasons_of_values: their seasons; window: the
    full seasons counted as today's league."""
    v = np.asarray(values, dtype=float)
    s = np.asarray(seasons_of_values)
    inside = np.isin(s, window)
    x = v[inside & (v >= u)]
    if len(x) < 15:
        raise ValueError("too few performances above the bar")
    rate = len(x) / len(window)
    alpha, beta, kind = _fits(x, u)
    other = "exp" if kind == "power" else "power"
    p = {k: _cond(target, u, alpha, beta, k) for k in ("power", "exp")}
    per_season = {k: -math.expm1(-rate * p[k]) for k in p}

    # back-test: fit on the first half, predict the second half's count above
    # the level the top ~10% of performances reach
    half = len(window) // 2
    early, late = window[:half], window[half:]
    xe = v[np.isin(s, early) & (v >= u)]
    xl = v[np.isin(s, late) & (v >= u)]
    back = None
    if len(xe) >= 10 and len(xl) >= 10:
        level = float(np.quantile(np.concatenate([xe, xl]), 0.9))
        ae, be, ke = _fits(xe, u)
        expected = len(xe) / len(early) * len(late) * _cond(level, u, ae, be, ke)
        back = {"level": level, "early": f"{early[0]} to {early[-1]}", "late": f"{late[0]} to {late[-1]}",
                "expected": float(expected), "actual": int((xl >= level).sum()), "kind": ke}

    return {
        "rate": rate, "count": int(len(x)), "window": f"{window[0]} to {window[-1]}",
        "seasons": len(window), "u": u, "target": target, "best": float(x.max()),
        "alpha": alpha, "beta": beta, "kind": kind, "other": other,
        "p_cond": p[kind], "p_cond_other": p[other],
        "per_season": per_season[kind], "per_season_other": per_season[other],
        "years": years_to(per_season[kind]), "years_other": years_to(per_season[other]),
        "backtest": back,
    }


def years_to(p_season):
    """Median wait in seasons for something with this per-season chance."""
    if p_season <= 0:
        return math.inf
    return math.log(0.5) / math.log1p(-p_season)


def chance_within(p_season, years):
    return -math.expm1(years * math.log1p(-p_season)) if p_season < 1 else 1.0


def project_auto(values, seasons_of_values, full_seasons, cutoffs, target, windows=(5, 8, 10)):
    """Try each (window, cutoff); keep the one whose back-test came closest to
    what actually happened, and report the spread of the others."""
    tried = []
    for n in windows:
        for u in cutoffs:
            try:
                r = project(values, seasons_of_values, full_seasons[-n:], u, target)
            except ValueError:
                continue
            b = r["backtest"]
            if not b or b["actual"] == 0 or b["expected"] <= 0:
                continue
            r["backtest_error"] = abs(math.log(b["expected"] / b["actual"]))
            tried.append(r)
    if not tried:
        raise ValueError("no fit passed a back-test")
    best = min(tried, key=lambda r: r["backtest_error"])
    finite = [r["years"] for r in tried if math.isfinite(r["years"])]
    best["range_years"] = (min(finite), max(finite)) if finite else (math.inf, math.inf)
    best["tried"] = len(tried)
    return best
