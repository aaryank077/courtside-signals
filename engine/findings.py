"""Findings for the home page: evergreen questions answered from the data,
each with a headline, a detail line, a small chart and a question to ask for
more. Computed from courtside.db; a finding whose data isn't loaded is skipped.

    findings(conn) -> [{"id", "kicker", "title", "headline", "detail", "ask", "chart"}]
"""

import pandas as pd

from engine.images import image_for

from engine import awards
from engine.vocab import CURRENT_SEASON

REFERENCE_DECADE = "2000s"  # rate findings compare the last three seasons with this
RECENT_SEASONS = 5      # "now" = the last five seasons with the award given
MIN_PER_DECADE = 5      # decades with fewer selections are left off the chart


def _season_year(season):
    return int(season[:4])


def _age_finding(conn):
    """Stars' ages, as an article that goes from the average to the far end
    (engine/ages.py). The carousel card keeps the multiples chart."""
    from engine import ages
    groups = _age_groups(conn)
    story = ages.story(conn)
    if not story:
        return None
    w = story["windows"]
    return {"id": "stars_age", "kicker": "Age", "title": story["title"],
            "headline": story["headline"],
            "detail": (f"The average All-NBA age over {w.iloc[-1]['label']} is "
                       f"{w.iloc[-1]['mean']:.1f}, ordinary for any era. The share aged "
                       f"{ages.OLD}+ is a record. Ages are on February 1 of each season."),
            "ask": "Are superstars older now than earlier?",
            "chart": next(b["chart"] for b in story["blocks"] if b["type"] == "figure"),
            "groups": groups,
            "article": {"dek": story["dek"], "blocks": story["blocks"], "method": story["method"]}}


def _age_groups(conn):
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
    return groups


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
    chart = {"type": "series", "unit": "per season",
             "points": [{"season": r["season"], "value": r["rate"]} for r in full],
             "current": ({"season": current["season"], "value": current["rate"]}
                         if current and current["games"] else None)}
    f = {"id": fid, "kicker": kicker, "title": title, "headline": headline, "detail": detail,
         "ask": ask, "chart": chart}
    f["article"] = _rate_article(H, games, line, noun, text, full, current, decades, ref, recent,
                                 peak, low, chart)
    return f


def _rate_article(H, games, line, noun, text, full, current, decades, ref, recent, peak, low, chart):
    """The rate finding as a short article: the raw count, then the count
    adjusted for league size, then every era, then who is doing it."""
    lower = noun.lower()
    last = full[-1]
    hits = H.matches(games, line)
    span = [r["season"] for r in full[-3:]]
    lately = hits[hits["season"].isin(span)]
    who = lately["player_name"].value_counts()
    first = full[0]["season"]
    blocks = []
    P = lambda t: blocks.append({"type": "p", "text": t})
    Hd = lambda t: blocks.append({"type": "h", "text": t})

    lede = f"There were {last['games']} games with {text} in {last['season']}."
    if last["leader"]:
        lede += (f" {last['leader']} had the most, {last['leader_games']}.")
    P(lede)

    Hd("Start with the raw count")
    raw_recent = sum(r["games"] for r in full[-3:]) / 3
    peak_rows = [r for r in full if r["season"].startswith(peak["decade"][:3])]
    raw_peak = sum(r["games"] for r in peak_rows) / len(peak_rows)
    teams_peak = sum(r["team_games"] for r in peak_rows) / len(peak_rows) / 82
    P(f"The simplest number is how many happened: {raw_recent:.0f} a season over the last three "
      f"seasons ({span[0]} to {span[-1]}).")
    if peak["decade"] != f"{_season_year(span[-1]) // 10 * 10}s":
        P(f"In the {peak['decade']} it was {raw_peak:.0f} a season. But raw counts mislead across "
          f"eras: the league then played about {teams_peak:.0f} teams' worth of 82-game "
          f"schedules, against 30 now.")

    Hd("Adjust for the size of the league")
    P(f"So every season here is scaled to today's schedule, 30 teams playing 82 games. On that "
      f"basis the last three seasons average {recent:.0f} a season"
      + (f", against {ref:.0f} in the {REFERENCE_DECADE} ({recent / ref:.1f}×)" if ref else "")
      + (f" and {peak['rate']:.0f} in the {peak['decade']}."
         if peak["decade"] not in (REFERENCE_DECADE, f"{_season_year(span[-1]) // 10 * 10}s") else "."))
    blocks.append({"type": "figure", "title": f"{noun} per season, at today's league size",
                   "chart": chart,
                   "caption": f"Games with {text}, {first} to {last['season']}, from box scores. "
                              "The dot is this season's pace."})

    Hd("Against every era")
    P(f"By decade, the peak was the {peak['decade']} at {peak['rate']:.0f} a season and the low "
      f"was the {low['decade']} at {low['rate']:.0f}" + (f", when box scores are thinnest." if low["decade"] < "1960s" else "."))
    blocks.append({"type": "figure", "title": f"{noun} per season, by decade",
                   "chart": {"type": "bars", "unit": "per season",
                             "highlight": len(decades) - 1,
                             "items": [{"label": d["decade"], "tick": d["decade"], "value": d["rate"]}
                                       for d in decades]},
                   "caption": "Each decade's average season, scaled to 30 teams and 82 games."})

    if len(who):
        Hd("Who is doing it")
        top = who.head(3)
        P(f"{who.size} different players had at least one over {span[0]} to {span[-1]}. "
          f"The most: " + ", ".join(f"{n} ({c})" for n, c in top.items()) + ".")
        share = top.iloc[0] / who.sum()
        if share >= 0.15:
            P(f"{top.index[0]} alone accounts for {share:.0%} of them, so one player's health or "
              f"role moves the league number.")

    if current and current["games"]:
        Hd("This season")
        lo, hi = H.poisson_range(current["games"])
        scale = current["rate"] / current["games"] if current["games"] else 0
        P(f"{current['games']} so far, a pace of {current['rate']:.0f} over a full season. "
          f"It's early, so the true pace could be anywhere from about {lo * scale:.0f} to "
          f"{hi * scale:.0f}." + (f" {current['leader']} leads with {current['leader_games']}."
                                 if current["leader"] else ""))
    method = [
        {"title": "Counting", "text": f"Every game with {text}, from box scores. Seasons where "
                                      "the stat wasn't recorded for most games are left out."},
        {"title": "League size", "text": "Each season is scaled to 30 teams × 82 games, so a "
                                         "9-team season compares fairly with today."},
        {"title": "This season's range", "text": "A 90% interval for a count this small "
                                                 "(exact Poisson), scaled to a full season."},
    ]
    dek = None
    if ref:
        dek = (f"{recent / ref:.1f} times as many as in the {REFERENCE_DECADE}, once seasons are "
               f"scaled to today's league." if recent >= ref else
               f"{1 - recent / ref:.0%} fewer than in the {REFERENCE_DECADE}, once seasons are "
               f"scaled to today's league.")
    return {"dek": dek, "blocks": blocks, "method": method}


def _rebound_finding(conn):
    """The 20-rebound rate, plus why (engine/rebounding.py)."""
    f = _rate_finding(conn, {"reb": 20}, "twenty_rebound_games", "Rebounding",
                      "Did the 20-rebound game disappear?",
                      "Why did 20-rebound games disappear?", "20-rebound games")
    if not f:
        return None
    try:
        from engine import careers, history, rebounding as RB
        df = RB.seasons_table(careers.load(conn), history.load(conn)[1],
                              pd.read_sql("SELECT * FROM player_size", conn))
        _, _, eff = RB.breakdown(df)
        f["detail"] = (f"Since the {RB.THEN}: fewer rebounds to grab ({eff['available']:+.0%}) and "
                       f"fewer minutes for the top rebounders ({eff['top_mpg']:+.0%}), partly offset by "
                       f"a bigger share while they play ({eff['share_on_floor']:+.0%}). Not size: "
                       f"they're taller than ever. " + f["detail"])
        a, b, _ = RB.breakdown(df)
        why = [
            {"type": "h", "text": "Why: fewer rebounds to go around"},
            {"type": "p", "text": f"A 20-rebound game needs rebounds to exist. In the {RB.THEN} a game "
                                  f"had about {a['available']:.0f} available; over the last {RB.RECENT} "
                                  f"seasons it's {b['available']:.0f} ({eff['available']:+.0%}). Teams "
                                  f"shoot better ({a['fg_pct']:.1%} then, {b['fg_pct']:.1%} now), so "
                                  f"fewer shots come off the rim."},
            {"type": "p", "text": f"The best rebounders also play less: {a['top_mpg']:.0f} minutes a "
                                  f"game for the top 10 then, {b['top_mpg']:.0f} now ({eff['top_mpg']:+.0%})."},
            {"type": "p", "text": f"While they're on the floor they actually grab more: "
                                  f"{a['share_on_floor']:.1%} of available rebounds then, "
                                  f"{b['share_on_floor']:.1%} now ({eff['share_on_floor']:+.0%}). That "
                                  f"offsets part of the drop, not all of it."},
            {"type": "p", "text": f"It isn't size. The top rebounders average "
                                  f"{RB.height_text(b['height_top'])} now against "
                                  f"{RB.height_text(a['height_top'])} in the {RB.THEN}."},
            {"type": "figure", "title": "Top-10 rebounders: then vs now",
             "chart": {"type": "pairs", "then": RB.THEN, "now": f"last {RB.RECENT} seasons",
                       "items": [
                           {"label": "Rebounds per game", "then": round(a["top_rpg"], 1), "now": round(b["top_rpg"], 1)},
                           {"label": "Rebounds available per game", "then": round(a["available"]), "now": round(b["available"])},
                           {"label": "Minutes per game", "then": round(a["top_mpg"], 1), "now": round(b["top_mpg"], 1)},
                           {"label": "Share of rebounds while on floor (%)", "then": round(a["share_on_floor"] * 100, 1), "now": round(b["share_on_floor"] * 100, 1)}]},
             "caption": "Each season's top 10 in rebounds per game, averaged over the era."},
        ]
        p36 = RB.per36_by_decade(conn, current=CURRENT_SEASON)
        p36_text, p36_nums = RB.per36_summary(p36)
        recent = p36[p36["decade"] >= "1980s"]
        if p36_text:
            why += [
                {"type": "h", "text": "Account for minutes"},
                {"type": "p", "text": p36_text},
                {"type": "figure", "title": "20-rebound games per 1,000 team games, by decade since the 1980s",
                 "chart": {"type": "lines", "unit": "per 1,000 team games",
                           "x": recent["decade"].tolist(),
                           "series": [
                               {"label": "20+ rebounds", "values": recent["raw_rate"].round(1).tolist()},
                               {"label": f"20+ per 36 minutes ({RB.P36_MIN}+ min)",
                                "values": recent["per36_rate"].round(1).tolist()}]},
                 "caption": f"Per-36 counts a game at its rate over 36 minutes, among games of {RB.P36_MIN}+ "
                            f"minutes. The chart starts in the 1980s so the recent crossover shows; the 1960s ran "
                            f"{p36.iloc[0]['raw_rate']:.0f} raw and {p36.iloc[0]['per36_rate']:.0f} per 36 "
                            f"(scaled up for the {1 - p36.iloc[0]['coverage']:.0%} of games without minutes)."},
            ]
            f["detail"] += f" Per 36 minutes, about {p36_nums['share']:.0%} of the long drop is minutes."
        blocks = f["article"]["blocks"]
        at = next((i for i, x in enumerate(blocks) if x.get("text") == "Who is doing it"), len(blocks))
        blocks[at:at] = why
        f["article"]["method"].append({"title": "Why", "text": "Top rebounders' per-game total is "
            "rebounds available × minutes played × share grabbed while on the floor; each change "
            "is shown holding the other two fixed. Top 10 = each season's top 10 in rebounds per game."})
    except Exception:
        f["ask"] = "How rare is a 20-rebound game?"
    return f


def findings(conn):
    out = []
    builders = [
        _age_finding,
        lambda c: _rate_finding(c, {"pts": 40}, "forty_point_games", "Scoring",
                                "Are 40-point games back?", "How rare is a 40-point game?",
                                "40-point games"),
        _rebound_finding,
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
            f["image"] = image_for(f["id"])
            out.append(f)
    return out
