"""What the coach-by-game table (engine/coaches.py) can answer.

- careers: games, wins, losses, teams, seasons, active or not
- head to head: games where two coaches faced each other
- mid-season firings: does the team do better under the new coach, and is that
  more than a similarly bad team improves anyway (regression to the mean)?
- arrivals: how much a team's scoring margin changes in a new coach's first
  season, beyond what a team with that margin would usually change by
"""

import numpy as np
import pandas as pd

from engine.vocab import CURRENT_SEASON


def careers(cg):
    g = cg.groupby("coach")
    out = g.agg(games=("win", "size"), wins=("win", "sum"), first=("season", "min"), last=("season", "max"),
                margin=("plus_minus", "mean")).reset_index()
    out["losses"] = out["games"] - out["wins"]
    out["pct"] = out["wins"] / out["games"]
    teams = cg.groupby("coach")["team"].agg(lambda s: list(dict.fromkeys(s)))
    out["teams"] = out["coach"].map(teams)
    out["active"] = out["last"] == CURRENT_SEASON
    return out.sort_values("wins", ascending=False).reset_index(drop=True)


def by_team(cg, coach):
    c = cg[cg["coach"] == coach]
    out = c.groupby("team_id").agg(team=("team", "last"), games=("win", "size"), wins=("win", "sum"),
                                   first=("season", "min"), last=("season", "max")).reset_index()
    out["losses"] = out["games"] - out["wins"]
    out["pct"] = out["wins"] / out["games"]
    return out.sort_values("first")


def head_to_head(cg, a, b):
    ga = cg[cg["coach"] == a][["game_id", "win", "team", "season"]]
    gb = cg[cg["coach"] == b][["game_id"]]
    m = ga.merge(gb, on="game_id")
    return {"games": len(m), "a_wins": int(m["win"].sum()), "b_wins": int(len(m) - m["win"].sum()),
            "first": m["season"].min() if len(m) else None, "last": m["season"].max() if len(m) else None}


def _team_seasons(cg):
    """Per team-season, games in order with coach, win and margin."""
    return {k: g.sort_values("game_date").reset_index(drop=True)
            for k, g in cg.groupby(["season", "team_id"]) if len(g) >= 40}


def firings(cg, min_before=10, min_after=10, band=0.06):
    """Mid-season coaching changes. For each: win% before and after, the change,
    and the change for similar teams (same point in the season, win% within
    `band`) that kept their coach."""
    seasons = _team_seasons(cg)
    keep = []      # (season, games played, win% so far, win% rest) for unchanged team-seasons
    changes = []
    for (season, team_id), g in seasons.items():
        coaches = g["coach"].tolist()
        switch = [i for i in range(1, len(g)) if coaches[i] != coaches[i - 1]]
        wins = g["win"].to_numpy()
        if not switch:
            for k in range(min_before, len(g) - min_after, 5):
                keep.append((season, k, wins[:k].mean(), wins[k:].mean()))
            continue
        k = switch[0]
        if k < min_before or len(g) - k < min_after:
            continue
        changes.append({"season": season, "team": g["team"].iloc[-1], "out": coaches[k - 1],
                        "in": coaches[k], "games_before": k, "before": wins[:k].mean(),
                        "after": wins[k:].mean(), "margin_before": g["plus_minus"][:k].mean(),
                        "margin_after": g["plus_minus"][k:].mean()})
    ch = pd.DataFrame(changes)
    kp = pd.DataFrame(keep, columns=["season", "k", "before", "after"])
    if ch.empty or kp.empty:
        return ch, {}
    expected = []
    for _, r in ch.iterrows():
        sim = kp[(abs(kp["k"] - r["games_before"]) <= 5) & (abs(kp["before"] - r["before"]) <= band)]
        expected.append((sim["after"] - sim["before"]).mean() if len(sim) >= 20 else np.nan)
    ch["change"] = ch["after"] - ch["before"]
    ch["expected"] = expected
    ch["beyond"] = ch["change"] - ch["expected"]
    ok = ch.dropna(subset=["expected"])
    summary = {"changes": len(ch), "compared": len(ok),
               "before": float(ch["before"].mean()), "after": float(ch["after"].mean()),
               "change": float(ch["change"].mean()), "expected": float(ok["expected"].mean()),
               "beyond": float(ok["beyond"].mean()), "improved": float((ch["change"] > 0).mean()),
               "beat_expected": float((ok["beyond"] > 0).mean()),
               "first": ch["season"].min(), "last": ch["season"].max()}
    return ch.sort_values("season"), summary


def arrivals(cg):
    """A new coach's first full season with a team vs the team's previous season,
    in scoring margin, against the usual change for a team with that margin."""
    ts = cg.groupby(["team_id", "season"]).agg(margin=("plus_minus", "mean"), games=("win", "size"),
                                               coach=("coach", lambda s: s.value_counts().index[0]),
                                               coaches=("coach", "nunique"), team=("team", "last")).reset_index()
    ts = ts[ts["games"] >= 40].sort_values(["team_id", "season"])
    ts["prev_margin"] = ts.groupby("team_id")["margin"].shift()
    ts["prev_coach"] = ts.groupby("team_id")["coach"].shift()
    ts["prev_season"] = ts.groupby("team_id")["season"].shift()
    ts = ts.dropna(subset=["prev_margin"])
    # usual year-to-year change: margins drift back toward zero
    slope, intercept = np.polyfit(ts["prev_margin"], ts["margin"], 1)
    ts["expected"] = intercept + slope * ts["prev_margin"]
    new = ts[(ts["coach"] != ts["prev_coach"]) & (ts["coaches"] == 1)].copy()
    new["change"] = new["margin"] - new["prev_margin"]
    new["beyond"] = new["margin"] - new["expected"]
    return new, {"slope": float(slope), "intercept": float(intercept), "n": len(new)}


def coach_effects(cg, min_arrivals=2):
    new, fit = arrivals(cg)
    g = new.groupby("coach").agg(arrivals=("beyond", "size"), beyond=("beyond", "mean"),
                                 change=("change", "mean"), teams=("team", list)).reset_index()
    return g[g["arrivals"] >= min_arrivals].sort_values("beyond", ascending=False), new, fit
