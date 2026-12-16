"""Findings for the home page: evergreen questions answered from the data,
each with a headline, a detail line, a small chart and a question to ask for
more. Computed from courtside.db; a finding whose data isn't loaded is skipped.

    findings(conn) -> [{"id", "kicker", "title", "headline", "detail", "ask", "chart"}]
"""

import pandas as pd

from engine import awards
from engine.vocab import CURRENT_SEASON

REFERENCE_DECADE = "2000s"  # rate findings compare the last three seasons with this
RECENT_SEASONS = 5      # "now" = the last five seasons with the award given
MIN_PER_DECADE = 5      # decades with fewer selections are left off the chart


def _season_year(season):
    return int(season[:4])


def _age_finding(conn):
    df = awards.ages(conn)
    if df.empty:
        return None
    groups = []
    for key, label in awards.GROUPS.items():
        g = df[df["grp"] == key]
        if g["season"].nunique() < 15:
            continue
        seasons = sorted(g["season"].unique())
        if _season_year(seasons[-1]) < _season_year(CURRENT_SEASON) - 2:
            continue  # not loaded up to the last couple of seasons yet
        # the current season counts only once its award exists (scorers: in progress)
        recent_seasons = seasons[-RECENT_SEASONS:]
        recent = g[g["season"].isin(recent_seasons)]
        before = g[~g["season"].isin(recent_seasons)]
        decade = g.assign(decade=(g["season"].map(_season_year) // 10) * 10)
        by_decade = (decade.groupby("decade")["age"].agg(["mean", "size"]).reset_index())
        by_decade = by_decade[by_decade["size"] >= MIN_PER_DECADE]
        groups.append({
            "key": key, "label": label,
            "now": round(recent["age"].mean(), 1),
            "before": round(before["age"].mean(), 1),
            "since": seasons[0],
            "recent_span": f"{recent_seasons[0]} to {recent_seasons[-1]}",
            "decades": [{"decade": f"{int(r.decade)}s", "age": round(r.mean, 1), "n": int(r.size)}
                        for r in by_decade.itertuples()],
        })
    if len(groups) < 2:
        return None
    for g in groups:
        g["diff"] = round(g["now"] - g["before"], 1)
    older = [g for g in groups if g["diff"] >= 0.5]
    younger = [g for g in groups if g["diff"] <= -0.5]
    if len(older) > len(younger):
        headline = f"Mostly older: {len(older)} of {len(groups)} groups are older now than their long-run average."
    elif len(younger) > len(older):
        headline = f"Mostly younger: {len(younger)} of {len(groups)} groups are younger now than their long-run average."
    else:
        headline = "No clear trend: the groups split on whether stars are older now."
    biggest = max(groups, key=lambda g: abs(g["diff"]))
    direction = "older" if biggest["diff"] > 0 else "younger"
    detail = (f"Biggest change: {biggest['label']}, averaging {biggest['now']} over "
              f"{biggest['recent_span']} vs {biggest['before']} before, "
              f"{abs(biggest['diff'])} years {direction}. Ages are on February 1 of each season.")
    return {"id": "stars_age", "kicker": "Age", "title": "Are NBA stars getting older?",
            "headline": headline, "detail": detail,
            "ask": "Are superstars older now than earlier?",
            "chart": {"type": "multiples", "unit": "avg age", "groups": groups}}


def _rate_finding(conn, line, fid, kicker, title, ask, noun):
    from engine import history as H
    games, seasons = H.load(conn)
    if games.empty or len(seasons) < 50:
        return None
    rows = [r for r in H.season_rates(games, seasons, line) if r["recorded"]]
    full = [r for r in rows if r["season"] != CURRENT_SEASON]
    if len(full) < 30:
        return None
    current = next((r for r in rows if r["season"] == CURRENT_SEASON), None)
    last3 = full[-3:]
    recent = sum(r["rate"] for r in last3) / len(last3)
    by_decade = {}
    for r in full:
        by_decade.setdefault(f"{_season_year(r['season']) // 10 * 10}s", []).append(r["rate"])
    decades = [{"decade": d, "rate": round(sum(v) / len(v), 1)} for d, v in by_decade.items()]
    peak = max(decades, key=lambda d: d["rate"])
    low = min(decades, key=lambda d: d["rate"])
    text = H.line_text({k: f"{v}+" for k, v in line.items()})
    ref = next((d["rate"] for d in decades if d["decade"] == REFERENCE_DECADE), None)
    if not ref:
        headline = f"{recent:.0f} {noun.lower()} a season lately."
    elif recent >= 1.25 * ref:
        headline = (f"{noun} are up: {recent:.0f} a season lately, "
                    f"{recent / ref:.1f}× the {REFERENCE_DECADE}.")
    elif recent <= 0.8 * ref:
        headline = (f"{noun} are fading: {recent:.0f} a season lately, "
                    f"down from {ref:.0f} in the {REFERENCE_DECADE}.")
    else:
        headline = f"About steady: {recent:.0f} {noun.lower()} a season lately, {ref:.0f} in the {REFERENCE_DECADE}."
    detail = (f"Games with {text}, per season at today's league size (30 teams × 82 games). "
              f"Peak decade: the {peak['decade']} ({peak['rate']} a season); "
              f"lowest: the {low['decade']} ({low['rate']}).")
    if current and current["games"]:
        detail += f" This season is on pace for {current['rate']}."
    return {"id": fid, "kicker": kicker, "title": title, "headline": headline, "detail": detail,
            "ask": ask,
            "chart": {"type": "series", "unit": "per season",
                      "points": [{"season": r["season"], "value": r["rate"]} for r in full],
                      "current": ({"season": current["season"], "value": current["rate"]}
                                  if current and current["games"] else None)}}


def findings(conn):
    out = []
    builders = [
        _age_finding,
        lambda c: _rate_finding(c, {"pts": 40}, "forty_point_games", "Scoring",
                                "Are 40-point games back?", "How rare is a 40-point game?",
                                "40-point games"),
        lambda c: _rate_finding(c, {"reb": 20}, "twenty_rebound_games", "Rebounding",
                                "Did the 20-rebound game disappear?",
                                "How rare is a 20-rebound game?", "20-rebound games"),
        lambda c: _rate_finding(c, {"fg3m": 8}, "eight_three_games", "Shooting",
                                "How normal is an 8-three night now?",
                                "How rare is a game with 8 threes?", "8-three games"),
    ]
    for build in builders:
        try:
            f = build(conn)
        except Exception:
            f = None
        if f:
            out.append(f)
    return out
