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


def _rate_finding(conn, line, fid, kicker, title, ask, noun, since=None):
    """since: first season to count (the rebound story starts at the merger)."""
    from engine import history as H
    games, seasons = H.load(conn)
    if games.empty or len(seasons) < 50:
        return None
    rows = [r for r in H.season_rates(games, seasons, line) if r["recorded"]
            and (not since or r["season"] >= since)]
    full = [r for r in rows if r["season"] != CURRENT_SEASON]
    if len(full) < 30:
        return None
    current = next((r for r in rows if r["season"] == CURRENT_SEASON), None)
    last3 = full[-3:]
    recent = sum(r["rate"] for r in last3) / len(last3)
    by_decade = {}
    for r in full:
        d = f"{_season_year(r['season']) // 10 * 10}s"
        if since and r["season"][:3] == since[:3] and since[3] != "0":
            d = f"late {d}"          # a partial first decade
        by_decade.setdefault(d, []).append(r["rate"])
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
    detail = (f"Games with {text}{f' since {since}' if since else ''}, per season at today's league size (30 teams × 82 games). "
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
    peak_rows = [r for r in full if r["season"].startswith(peak["decade"].split()[-1][:3])]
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
    """The 20-rebound rate since the ABA merger, plus why (engine/rebounding.py).
    Starting in 1976-77 keeps one league with all its best players and the
    same box-score stats; the 1960s ran at twice today's rebounds a game."""
    from engine import rebounding as RB
    f = _rate_finding(conn, {"reb": 20}, "twenty_rebound_games", "Rebounding",
                      "Did the 20-rebound game disappear?",
                      "Why did 20-rebound games disappear?", "20-rebound games", since=RB.SINCE)
    if not f:
        return None
    blocks = f["article"]["blocks"]
    blocks.insert(1, {"type": "p", "text": f"Everything here starts in {RB.SINCE}, the first season after the "
                      "ABA merger: one league with all the best players, and box scores that record the same "
                      "things from then on. Earlier eras, when a game had far more missed shots to chase, "
                      "would make any later decade look like a collapse."})
    f["article"]["method"].insert(0, {"title": "Period", "text": f"From {RB.SINCE}, the first post-merger "
        f"season. The {RB.THEN} are {RB.THEN_SEASONS[0]} to {RB.THEN_SEASONS[1]}."})
    try:
        from engine import careers, history
        df = RB.seasons_table(careers.load(conn), history.load(conn)[1],
                              pd.read_sql("SELECT * FROM player_size", conn))
        df = df[df["season"] >= RB.SINCE]
        a, b, eff = RB.breakdown(df)
        # lead with whichever change is biggest, so the story follows the numbers
        named = {"available": "fewer rebounds to grab", "top_mpg": "fewer minutes for the top rebounders"}
        drops = sorted(((eff[k], k) for k in named if eff[k] < 0))
        parts = [f"{named[k]} ({v:+.0%})" for v, k in drops]
        lead = (f"From the {RB.THEN} to now: " + " and ".join(parts) if parts else f"From the {RB.THEN} to now")
        offset = (f", partly offset by a bigger share while they play ({eff['share_on_floor']:+.0%})"
                  if eff["share_on_floor"] > 0.02 else "")
        taller = b["height_top"] >= a["height_top"]
        f["detail"] = (lead + offset + "." + (" Not size: they're taller than ever." if taller else "")
                       + " " + f["detail"])
        main = drops[0][1] if drops else None
        why = [{"type": "h", "text": "Why: the best rebounders play less" if main == "top_mpg"
                else "Why: fewer rebounds to go around"}]
        mins = {"type": "p", "text": f"The top 10 rebounders played {a['top_mpg']:.1f} minutes a game in the "
                                     f"{RB.THEN}; over the last {RB.RECENT} seasons it's {b['top_mpg']:.1f} "
                                     f"({eff['top_mpg']:+.0%}). A 20-rebound night is much harder in 32 minutes "
                                     f"than in 36." if b["top_mpg"] < 33 else
                                     f"The top 10 rebounders played {a['top_mpg']:.1f} minutes a game in the "
                                     f"{RB.THEN}; over the last {RB.RECENT} seasons it's {b['top_mpg']:.1f} "
                                     f"({eff['top_mpg']:+.0%})."}
        shot = abs(b["fg_pct"] - a["fg_pct"]) < 0.01
        avail = {"type": "p", "text": f"There are also fewer rebounds in a game: about {a['available']:.0f} then, "
                                      f"{b['available']:.0f} now ({eff['available']:+.0%})."
                                      + (f" It isn't better shooting: field-goal percentage is "
                                         f"{a['fg_pct']:.1%} then, {b['fg_pct']:.1%} now." if shot else
                                         f" Teams shoot {'better' if b['fg_pct'] > a['fg_pct'] else 'worse'} "
                                         f"({a['fg_pct']:.1%} then, {b['fg_pct']:.1%} now).")}
        why += [mins, avail] if main == "top_mpg" else [avail, mins]
        if eff["share_on_floor"] > 0.02:
            why.append({"type": "p", "text": f"While they're on the floor they actually grab more: "
                                             f"{a['share_on_floor']:.1%} of available rebounds then, "
                                             f"{b['share_on_floor']:.1%} now ({eff['share_on_floor']:+.0%}). "
                                             f"That offsets part of the drop, not all of it."})
        why.append({"type": "p", "text": (f"It isn't size. The top rebounders average "
                                          f"{RB.height_text(b['height_top'])} now against "
                                          f"{RB.height_text(a['height_top'])} in the {RB.THEN}.") if taller else
                    f"They are a little shorter: {RB.height_text(b['height_top'])} now against "
                    f"{RB.height_text(a['height_top'])} in the {RB.THEN}."})
        why.append({"type": "figure", "title": "Top-10 rebounders: then vs now",
             "chart": {"type": "pairs", "then": RB.THEN, "now": f"last {RB.RECENT} seasons",
                       "items": [
                           {"label": "Rebounds per game", "then": round(a["top_rpg"], 1), "now": round(b["top_rpg"], 1)},
                           {"label": "Minutes per game", "then": round(a["top_mpg"], 1), "now": round(b["top_mpg"], 1)},
                           {"label": "Rebounds available per game", "then": round(a["available"]), "now": round(b["available"])},
                           {"label": "Share of rebounds while on floor (%)", "then": round(a["share_on_floor"] * 100, 1), "now": round(b["share_on_floor"] * 100, 1)}]},
             "caption": f"Each season's top 10 in rebounds per game, averaged over {RB.THEN_SEASONS[0]} to "
                        f"{RB.THEN_SEASONS[1]} and the last {RB.RECENT} seasons."})
        p36 = RB.per36_by_decade(conn, current=CURRENT_SEASON)
        p36_text, p36_nums = RB.per36_summary(p36)
        if p36_text:
            why += [
                {"type": "h", "text": "Account for minutes"},
                {"type": "p", "text": p36_text},
                {"type": "figure", "title": f"20-rebound games per 1,000 team games since {RB.SINCE}",
                 "chart": {"type": "lines", "unit": "per 1,000 team games",
                           "x": p36["decade"].tolist(),
                           "series": [
                               {"label": "20+ rebounds", "values": p36["raw_rate"].round(1).tolist()},
                               {"label": f"20+ per 36 minutes ({RB.P36_MIN}+ min)",
                                "values": p36["per36_rate"].round(1).tolist()}]},
                 "caption": f"Per-36 counts a game at its rate over 36 minutes, among games of {RB.P36_MIN}+ "
                            f"minutes. The {RB.THEN} are {RB.THEN_SEASONS[0]} to {RB.THEN_SEASONS[1]}."},
            ]
            f["detail"] += f" Per 36 minutes, about {p36_nums['share']:.0%} of the drop is minutes."
        at = next((i for i, x in enumerate(blocks) if x.get("text") == "Who is doing it"), len(blocks))
        blocks[at:at] = why
        f["article"]["method"].append({"title": "Why", "text": "Top rebounders' per-game total is "
            "rebounds available × minutes played × share grabbed while on the floor; each change "
            "is shown holding the other two fixed. Top 10 = each season's top 10 in rebounds per game."})
    except Exception:
        f["ask"] = "How rare is a 20-rebound game?"
    return f


FORTY_SINCE = "1976-77"     # the merger, as in the rebound story


def _forty_finding(conn):
    """Not "40-point games are back" (everyone knows): who scores them. Since
    the merger, how many different players and teams had one each season,
    and how much of the total the top three scorers took. Win rate alongside,
    so it's clear these aren't empty numbers on bad teams."""
    from engine import rebounding as RB
    g = pd.read_sql("SELECT season, player_name, team, wl FROM league_games "
                    "WHERE pts >= 40 AND season >= ?", conn, params=[FORTY_SINCE])
    if g.empty:
        return None
    done = g[g["season"] != CURRENT_SEASON]
    by = done.groupby("season")
    s = pd.DataFrame({"games": by.size(), "players": by["player_name"].nunique(),
                      "teams": by["team"].nunique(),
                      "top3": by["player_name"].agg(lambda x: x.value_counts().head(3).sum() / len(x)),
                      "win": by["wl"].agg(lambda x: (x == "W").mean())}).reset_index()
    if len(s) < 30:
        return None
    # the league's size each season (22 teams in 1976-77, 30 since 2004-05)
    league = pd.read_sql("SELECT season, COUNT(DISTINCT team) AS n FROM league_games WHERE season >= ? "
                         "GROUP BY season", conn, params=[FORTY_SINCE]).set_index("season")["n"]
    s["team_share"] = s["teams"] / s["season"].map(league)
    s["period"] = s["season"].map(lambda x: RB.period(x, FORTY_SINCE))
    per = s.groupby("period", sort=False)[["players", "teams", "top3", "win"]].mean().reset_index()
    recent = s.tail(5)
    before = s[s["season"] < "2020-21"]
    last = s.iloc[-1]
    peak_before = before.loc[before["players"].idxmax()]
    r_players, b_players = recent["players"].mean(), before["players"].mean()
    r_top3, b_top3 = recent["top3"].mean(), before["top3"].mean()
    r_teams = recent["teams"].mean()
    r_tshare, b_tshare = recent["team_share"].mean(), before["team_share"].mean()
    r_win, b_win = recent["win"].mean(), before["win"].mean()
    span = f"{recent['season'].iloc[0]} to {recent['season'].iloc[-1]}"
    lately = done[done["season"].isin(recent["season"])]
    who = lately["player_name"].value_counts()
    cur = g[g["season"] == CURRENT_SEASON]

    headline = (f"Scoring 40 isn't a star's trademark anymore: {r_players:.0f} different players a season "
                f"lately, against {b_players:.0f} from the merger to 2020.")
    same_win = abs(r_win - b_win) < 0.02
    win_text = (f"Their teams still win {r_win:.0%} of those games, the same as before." if same_win else
                f"Their teams win {r_win:.0%} of those games ({b_win:.0%} before).")
    detail = (f"Over the last five seasons ({span}), {r_teams:.0f} of 30 teams a season had someone score 40, "
              f"and the three players with the most took {r_top3:.0%} of them, against {b_top3:.0%} before. "
              + win_text)
    chart = {"type": "series", "unit": "different players with a 40-point game", "label": "Players per season",
             "points": [{"season": r.season, "value": int(r.players)} for r in s.itertuples()],
             "current": None}
    blocks = []
    P = lambda t: blocks.append({"type": "p", "text": t})
    Hd = lambda t: blocks.append({"type": "h", "text": t})
    P(f"{int(last['players'])} different players scored 40 in {last['season']}, on {int(last['teams'])} different teams. "
      f"Before 2020 the most in a season was {int(peak_before['players'])}, in {peak_before['season']}.")
    Hd("More players, not just more games")
    P(f"The usual story is that there are more 40-point games. The bigger change is who has them. From the merger "
      f"to 2020, a season averaged {b_players:.0f} different players with one; over the last five it's "
      f"{r_players:.0f}.")
    blocks.append({"type": "figure", "title": f"Different players with a 40-point game, {FORTY_SINCE[:4]} to now",
                   "chart": chart,
                   "caption": f"Regular season, from box scores, {FORTY_SINCE} on. Shortened seasons "
                              "(1998-99, 2011-12, 2019-20, 2020-21) dip partly because there were fewer games."})
    Hd("The stars' share fell")
    P(f"Each season, the three players with the most 40-point games used to account for {b_top3:.0%} of them. "
      f"Lately it's {r_top3:.0%}. And {r_tshare:.0%} of teams have a 40-point scorer in a season ({r_teams:.0f} of 30), "
      f"against {b_tshare:.0%} of the league before.")
    blocks.append({"type": "figure", "title": "Share of 40-point games by each season's top three, by period",
                   "chart": {"type": "bars", "unit": "% of the season's 40-point games",
                             "highlight": len(per) - 1,
                             "items": [{"label": r.period, "tick": r.period, "value": round(r.top3 * 100)}
                                       for r in per.itertuples()]},
                   "caption": "Each season's three players with the most 40-point games, their share of the "
                              "season's total, averaged over the period."})
    Hd("Not empty numbers")
    P(f"It isn't a story of scorers piling up points on losing teams: their teams have won {r_win:.0%} of 40-point "
      f"games over the last five seasons" + (", the same as from the merger to 2020." if same_win else
                                             f", against {b_win:.0%} from the merger to 2020."))
    if len(who):
        Hd("Who is doing it")
        top = who.head(3)
        P(f"{who.size} different players had at least one over {span}. The most: "
          + ", ".join(f"{n} ({c})" for n, c in top.items()) + f", together {top.sum() / who.sum():.0%} of them.")
    if len(cur):
        Hd("This season")
        P(f"{cur['player_name'].nunique()} different players so far, on {cur['team'].nunique()} teams, in "
          f"{len(cur)} games.")
    method = [{"title": "Period", "text": f"Regular seasons from {FORTY_SINCE}, the first after the ABA merger."},
              {"title": "Counting", "text": "Every regular-season game with 40 or more points, from box scores. "
                                            "Top three = each season's three players with the most."},
              {"title": "Before and lately", "text": f"\"Before\" is {FORTY_SINCE} to 2019-20; \"lately\" the last "
                                                     f"five complete seasons ({span})."}]
    dek = (f"{r_players:.0f} different players a season lately, against {b_players:.0f} before 2020, and the top "
           f"three's share down from {b_top3:.0%} to {r_top3:.0%}.")
    return {"id": "forty_point_games", "kicker": "Scoring", "title": "Who gets to score 40?",
            "headline": headline, "detail": detail, "ask": "Who has the most 40-point games this season?",
            "chart": chart, "article": {"dek": dek, "blocks": blocks, "method": method}}


def findings(conn):
    out = []
    builders = [
        _age_finding,
        _forty_finding,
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
