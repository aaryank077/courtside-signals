"""When will anyone break a career record? A simulation, not a pick of who.

The question isn't whether LeBron or Harden can catch Stockton; it's how long,
given how the league produces careers, until someone does. The model:

1. Careers in today's terms. Every player-season since 1946-47 is scaled by
   how much more or less of the stat the league produced that season than in
   the last three seasons (league per-team-game rates, capped at 0.5-2x), so a
   1990s assist counts as what it would be worth now.
2. How often a record-level career happens. From finished careers (debuts
   from 1970 to 20 years ago), fit the upper tail of career totals (a
   power-law or exponential tail, whichever matches the top careers better)
   and read off the chance that one new player ends above the record. Times
   the number of players who debut each year, that's how many record-level
   careers a season's newcomers produce on average.
3. How long such a career takes. Paths of the longest elite careers, scaled
   to finish just above the record, give the season of the career it passes
   the mark.
4. Players already in the league. Each active player is projected from
   finished careers that had a similar total at the same point (same number
   of seasons, within 20-25%), scaled to his total.
5. Simulate many futures: each year a new class arrives and may contain a
   record-breaker; active players may get there first. If the record holder
   is active, the target is his projected final total, not today's.

The answer is the distribution of the first year someone passes the mark.
It assumes the league keeps producing the stat at today's rate.
"""

import math

import numpy as np
import pandas as pd

from engine.vocab import CURRENT_SEASON

SIMS = 4000
HORIZON = 100                 # years simulated
FINISHED_FROM = 1970          # debut years used for the tail and comparables
FINISHED_LAG = 20             # careers that began 20+ years ago are over
TAIL_K = 40                   # top careers used to fit the tail
FACTOR_RANGE = (0.5, 2.0)
SEED = 7


def season_year(season):
    return int(season[:4])


def era_factors(league_seasons, stat):
    """season -> multiplier that puts that season's totals in today's terms."""
    col = f"team_{stat}"
    if col not in league_seasons:
        return {}
    ls = league_seasons.dropna(subset=[col])
    ls = ls[ls[col] > 0]
    if ls.empty:
        return {}
    rate = ls.set_index("season")[col]   # already a per-team-game average
    full = [s for s in rate.index if s != CURRENT_SEASON]
    now = rate.loc[full[-3:]].mean()
    lo, hi = FACTOR_RANGE
    return {s: float(min(hi, max(lo, now / r))) for s, r in rate.items()}


def career_paths(totals, stat, factors, births=None):
    """Per player: debut year, last season year, and cumulative adjusted totals by season."""
    df = totals[["player_id", "player_name", "season", stat]].dropna(subset=[stat]).copy()
    df["adj"] = df[stat] * df["season"].map(factors).fillna(1.0)
    df = df.groupby(["player_id", "player_name", "season"], as_index=False)[["adj", stat]].sum()
    df["year"] = df["season"].map(season_year)
    df = df.sort_values(["player_id", "year"]).reset_index(drop=True)
    # one pass over plain arrays: grouping in pandas per player took ~2 s for 5,000 careers
    pids, names = df["player_id"].to_numpy(), df["player_name"].to_numpy()
    years, seasons = df["year"].to_numpy(), df["season"].to_numpy()
    adj, raw = df["adj"].to_numpy(dtype=float), df[stat].to_numpy(dtype=float)
    starts = np.flatnonzero(np.r_[True, pids[1:] != pids[:-1]])
    ends = np.r_[starts[1:], len(pids)]
    births = births or {}
    out = {}
    for a, b in zip(starts, ends):
        last = int(years[b - 1])
        # the season in progress is partial: careers are matched and projected
        # from completed seasons, and the projection covers this one
        stop = b - 1 if seasons[b - 1] == CURRENT_SEASON else b
        if stop == a:
            continue
        pid = pids[a]
        out[pid] = {"name": names[a], "debut": int(years[a]), "last": last,
                    "cum": np.cumsum(adj[a:stop]),          # today's terms
                    "raw": float(raw[a:stop].sum()),         # actual career total
                    "born": births.get(pid)}
    return out


class Tail:
    """P(career total > x) for one new player, from the top of finished careers."""

    def __init__(self, finals, k=TAIL_K):
        x = np.sort(np.asarray(finals, dtype=float))[::-1]
        x = x[x > 0]
        self.n, self.k = len(x), min(k, len(x) - 1)
        top, self.u = x[:self.k], x[self.k]
        self.alpha = 1.0 / np.mean(np.log(top / self.u))     # Hill estimate, power law
        self.beta = np.mean(top - self.u)                      # exponential scale
        # pick the tail that better reproduces the ranks of the top careers
        ranks = np.arange(1, self.k + 1)
        err_pow = np.mean((np.log(self._count(top, "power")) - np.log(ranks)) ** 2)
        err_exp = np.mean((np.log(self._count(top, "exp")) - np.log(ranks)) ** 2)
        self.kind = "power" if err_pow <= err_exp else "exp"

    def _count(self, x, kind):
        frac = (x / self.u) ** -self.alpha if kind == "power" else np.exp(-(x - self.u) / self.beta)
        return self.k * frac

    def p_above(self, x):
        if x <= self.u:
            return self.k / self.n
        return float(self._count(np.asarray(x, dtype=float), self.kind) / self.n)

    def sample_ratio(self, rng, size):
        """Final total / record for careers that do pass the record."""
        u = rng.random(size)
        if self.kind == "power":
            return (1 - u) ** (-1 / self.alpha)
        return None  # handled by the caller: exponential excess over the record


def _crossing(cum, target):
    hit = cum >= target
    first = int(hit.argmax())
    return first + 1 if hit[first] else None   # season of career (1 = rookie year)


NEIGHBORS = 30


def _recent(cum, k, n=2):
    """Average per-season output over the n seasons ending at season k."""
    lo = max(0, k - n)
    return (cum[k - 1] - (cum[lo - 1] if lo > 0 else 0.0)) / (k - lo)


def _comparables(p, finished):
    """The finished careers most like this one at the same point: same number of
    seasons, closest in total so far, recent output and (when both birthdates
    are known) age. Returns (comparables, typical distance)."""
    k = len(p["cum"])
    c, pace = p["cum"][-1], _recent(p["cum"], k)
    if c <= 0:
        return [], None
    age = (p["debut"] + k - 1) - p["born"] if p.get("born") else None
    scored = []
    for f in finished:
        if len(f["cum"]) < k or f["cum"][k - 1] <= 0:
            continue
        d = math.log(f["cum"][k - 1] / c) ** 2
        fp = _recent(f["cum"], k)
        d += 2 * math.log(max(fp, 1) / max(pace, 1)) ** 2   # recent output counts double
        if age is not None and f.get("born"):
            d += (((f["debut"] + k - 1) - f["born"] - age) / 3.0) ** 2
        elif age is not None:
            d += 0.15   # unknown age: a mild penalty
        scored.append((d, f))
    scored.sort(key=lambda t: t[0])
    best = scored[:NEIGHBORS]
    return [f for _, f in best], (math.sqrt(best[-1][0]) if best else None)


def _project(p, n, finished, rng):
    """n projected career paths for an active player, from comparable finished careers.
    Past seasons count at their actual totals; future seasons are in today's terms."""
    k, c = len(p["cum"]), p["cum"][-1]
    comps, _ = _comparables(p, finished)
    shift = p["raw"] - c
    if not comps or c <= 0:
        return [p["cum"] + shift] * n
    # the same few careers are drawn over and over: work each path out once
    paths = [np.concatenate([p["cum"], f["cum"][k:] * (c / f["cum"][k - 1])]) + shift for f in comps]
    return [paths[i] for i in rng.integers(0, len(comps), n)]


_SETUP_MEMO = {}


def _setup(totals, league_seasons, stat, births=None):
    """Career paths and finished careers for a stat. Remembered for the same
    input frames, so projecting ten challengers builds the paths once."""
    # keyed by a cheap fingerprint of the inputs, not their identity: the
    # cached table reads hand out a fresh copy each time (engine/frames.py)
    key = (stat, len(totals), float(pd.to_numeric(totals[stat], errors="coerce").sum()),
           len(league_seasons), len(births or {}))
    hit = _SETUP_MEMO.get(key)
    if hit is not None:
        return hit
    out = _setup_uncached(totals, league_seasons, stat, births)
    if len(_SETUP_MEMO) > 8:
        _SETUP_MEMO.clear()
    _SETUP_MEMO[key] = out
    return out


def _setup_uncached(totals, league_seasons, stat, births=None):
    now_year = season_year(CURRENT_SEASON)
    paths = career_paths(totals, stat, era_factors(league_seasons, stat), births)
    finished = [p for p in paths.values()
                if FINISHED_FROM <= p["debut"] <= now_year - FINISHED_LAG and p["last"] < now_year - 1]
    if len(finished) < 200:
        raise ValueError("not enough finished careers loaded")
    return now_year, paths, finished


def player_odds(totals, league_seasons, stat, record, player_id, holder_id=None,
                sims=SIMS, seed=SEED, births=None):
    """One active player's chance of passing the record (the holder's projected
    final total if he's active), and when, from comparable careers."""
    rng = np.random.default_rng(seed)
    now_year, paths, finished = _setup(totals, league_seasons, stat, births)
    p = paths.get(player_id)
    if p is None:
        raise ValueError("no season totals for that player")
    active = p["last"] >= now_year - 1
    holder = paths.get(holder_id) if holder_id is not None else None
    holder_active = holder is not None and holder["last"] >= now_year - 1
    targets = ([path[-1] for path in _project(holder, sims, finished, rng)]
               if holder_active else [record] * sims)
    targets = [max(record, t) for t in targets]
    projections = _project(p, sims, finished, rng) if active else [p["cum"] + (p["raw"] - p["cum"][-1])] * sims
    years, finals = [], []
    for path, target in zip(projections, targets):
        finals.append(path[-1])
        season = _crossing(path, target)
        if season is not None:
            years.append(max(now_year, p["debut"] + season - 1))
    # no comparable career may reach a record that only one player ever has, so
    # also read the chance off a lognormal fitted to the projected final totals
    logs = np.log(np.maximum(finals, 1.0))
    mu, sd = float(np.mean(logs)), float(np.std(logs)) or 1e-9
    z = (math.log(float(np.median(targets))) - mu) / sd
    p_smooth = 0.5 * math.erfc(z / math.sqrt(2))
    comps, spread = _comparables(p, finished)
    best = comps[:5]
    return {
        "name": p["name"], "active": active, "seasons": len(p["cum"]), "total": p["raw"],
        "p_pass": len(years) / sims,
        "p_smooth": p_smooth,
        "median_year": float(np.median(years)) if years else None,
        "final_median": float(np.median(finals)), "final_p90": float(np.percentile(finals, 90)),
        "target_median": float(np.median(targets)), "holder_active": holder_active,
        "comps": len(comps), "comp_spread": spread,
        "comp_examples": [f["name"] for f in best],
        "comp_detail": [{"name": f["name"], "then": round(float(f["cum"][len(p["cum"]) - 1])),
                         "final": round(float(f["cum"][-1])),
                         "scaled_final": round(float(f["cum"][-1] * p["cum"][-1] / f["cum"][len(p["cum"]) - 1]
                                                     + p["raw"] - p["cum"][-1]))}
                        for f in comps] if p["cum"][-1] > 0 else [],
        "sims": sims, "neighbors": NEIGHBORS, "finished": len(finished),
        "log_mu": mu, "log_sd": sd,
    }


def horizon(totals, league_seasons, stat, record, holder_id=None, sims=SIMS, seed=SEED,
            births=None):
    rng = np.random.default_rng(seed)
    now_year, paths, finished = _setup(totals, league_seasons, stat, births)
    tail = Tail([p["cum"][-1] for p in finished])

    debuts = pd.Series([p["debut"] for p in paths.values()])
    per_year = float(debuts[(debuts >= now_year - 10) & (debuts < now_year)].value_counts().mean())

    # elite career shapes: share of the final total reached by each season
    elite = sorted(finished, key=lambda p: p["cum"][-1], reverse=True)[:TAIL_K]
    shapes = [p["cum"] / p["cum"][-1] for p in elite]

    active = {pid: p for pid, p in paths.items() if p["last"] >= now_year - 1}

    project = lambda p, n: _project(p, n, finished, rng)

    # only active players with a real chance need projecting
    holder = active.get(holder_id) if holder_id is not None else None
    contenders = [p for pid, p in active.items() if pid != holder_id and p["cum"][-1] > 0.25 * record]
    contender_paths = {p["name"]: (p, project(p, sims)) for p in contenders}
    holder_finals = ([path[-1] for path in project(holder, sims)] if holder else [record] * sims)

    breaker_seasons = []
    first_year = np.full(sims, np.inf)
    who = np.empty(sims, dtype=object)
    lam_used = []
    for s in range(sims):
        target = max(record, holder_finals[s])
        best, by = np.inf, None
        for name, (p, projections) in contender_paths.items():
            season = _crossing(projections[s], target)
            if season is not None:
                year = p["debut"] + season - 1
                if year < now_year:
                    year = now_year
                if year < best:
                    best, by = year, name
        # future classes: Poisson count of record-level careers per class
        lam = per_year * tail.p_above(target)
        lam_used.append(lam)
        counts = rng.poisson(lam, HORIZON)
        for t in np.nonzero(counts)[0]:
            debut = now_year + 1 + int(t)
            if debut >= best:
                break
            for _ in range(counts[t]):
                shape = shapes[rng.integers(0, len(shapes))]
                if tail.kind == "power":
                    final = target * tail.sample_ratio(rng, 1)[0]
                else:
                    final = target + rng.exponential(tail.beta)
                season = _crossing(shape * final, target) or len(shape)
                year = debut + season - 1
                if year < best:
                    best, by, first_season = year, "a player not in the league yet", season
        if by == "a player not in the league yet":
            breaker_seasons.append(first_season)   # the one who gets there first
        first_year[s], who[s] = best, by

    years = first_year - now_year
    finite = np.isfinite(years)
    curve = [{"year": now_year + t, "p_broken": round(float(np.mean(years <= t)), 3)}
             for t in range(0, HORIZON + 1)]
    sources = pd.Series([w for w in who if w]).value_counts() / sims
    lam = float(np.median(lam_used))
    target = float(np.median([max(record, h) for h in holder_finals]))
    top = sorted(finished, key=lambda p: p["cum"][-1], reverse=True)[:5]
    record_holder = paths.get(holder_id) if holder_id is not None else None
    method = {
        "finished": len(finished), "debut_from": FINISHED_FROM, "debut_to": now_year - FINISHED_LAG,
        "top_finished": [{"name": p["name"], "adjusted": round(float(p["cum"][-1])),
                          "actual": round(p["raw"])} for p in top],
        "holder_adjusted": round(float(record_holder["cum"][-1])) if record_holder else None,
        "tail_k": tail.k, "tail_floor": round(float(tail.u)), "alpha": round(float(tail.alpha), 2),
        "beta": round(float(tail.beta)), "p_one": tail.p_above(target),
        "per_year": round(per_year, 1), "elite_shapes": len(shapes),
        "sims": sims, "years": HORIZON, "neighbors": NEIGHBORS,
    }
    return {
        "method": method,
        "median_years": float(np.median(years)) if np.mean(finite) >= 0.5 else math.inf,
        "p10_years": float(np.percentile(years, 10)),
        "p90_years": float(np.percentile(years, 90)) if np.mean(finite) >= 0.9 else math.inf,
        "p_by": {y: round(float(np.mean(years <= y - now_year)), 3) for y in (2030, 2035, 2040, 2050)},
        "p_never": round(float(np.mean(~finite)), 3),
        "curve": curve,
        "sources": {k: round(float(v), 3) for k, v in sources.items()},
        "per_year": round(per_year, 1),
        "classes_per_career": (1 / lam) if lam > 0 else math.inf,
        "career_seasons": float(np.median(breaker_seasons)) if breaker_seasons else None,
        "lambda": lam,
        "tail": tail.kind,
        "finished": len(finished),
        "holder_active": holder is not None,
        "target_median": float(np.median([max(record, h) for h in holder_finals])),
        "contenders": len(contenders),
    }
