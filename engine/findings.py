"""Findings for the home page: evergreen questions answered from the data,
each with a headline, a detail line, a small chart and a question to ask for
more. Computed from courtside.db; a finding whose data isn't loaded is skipped.

    findings(conn) -> [{"id", "kicker", "title", "headline", "detail", "ask", "chart"}]
"""

import re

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
    detail = (f"Games with {text}{f' since {since}' if since else ''}, per season, counted as if every season had today's 30 teams playing 82 games. "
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
    P(f"Older seasons had fewer teams and shorter schedules, so each season here is counted as if it had today's "
      f"30 teams playing 82 games. On that "
      f"basis the last three seasons average {recent:.0f} a season"
      + (f", against {ref:.0f} in the {REFERENCE_DECADE} ({recent / ref:.1f}×)" if ref else "")
      + (f" and {peak['rate']:.0f} in the {peak['decade']}."
         if peak["decade"] not in (REFERENCE_DECADE, f"{_season_year(span[-1]) // 10 * 10}s") else "."))
    blocks.append({"type": "figure", "title": f"{noun} per season (as if every season had 30 teams and 82 games)",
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
                   "caption": "Each decade's average season, counted as if it had 30 teams playing 82 games."})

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
        {"title": "League size", "text": "Each season is counted as if it had 30 teams playing 82 games, so a "
                                         "9-team season compares fairly with today."},
        {"title": "This season's range", "text": "A 90% interval for a count this small "
                                                 "(exact Poisson), scaled to a full season."},
    ]
    dek = None
    if ref:
        dek = (f"{recent / ref:.1f} times as many as in the {REFERENCE_DECADE}, once seasons are "
               f"counting every season as if it had today's 30 teams." if recent >= ref else
               f"{1 - recent / ref:.0%} fewer than in the {REFERENCE_DECADE}, once seasons are "
               f"counting every season as if it had today's 30 teams.")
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
    g = pd.read_sql("SELECT season, player_id, player_name, team, wl FROM league_games "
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
    # stars or not: each game's scorer by his All-Star picks up to that season
    try:
        stars = pd.read_sql("SELECT player_id, season FROM player_awards WHERE award = 'all_star'", conn)
    except Exception:
        stars = pd.DataFrame(columns=["player_id", "season"])
    if len(stars):
        picks = stars.groupby("player_id")["season"].apply(sorted).to_dict()
        d2 = done.copy()
        d2["picks"] = [sum(1 for x in picks.get(pid, []) if x <= ssn) for pid, ssn in zip(d2["player_id"], d2["season"])]
        late = d2["season"].isin(recent["season"])
        early = d2["season"] < "2020-21"
        share = lambda m, f: (f(d2[m]["picks"])).mean() if m.any() else 0
        none_l, none_b = share(late, lambda x: x == 0), share(early, lambda x: x == 0)
        few_l, few_b = share(late, lambda x: x.between(1, 2)), share(early, lambda x: x.between(1, 2))
        who_none = d2[late & (d2["picks"] == 0)]["player_name"].value_counts()
        Hd("It isn't role players")
        P(f"About {none_l:.0%} of 40-point games over the last five seasons came from players who had never made an "
          f"All-Star team at the time, and {few_l:.0%} from players with one or two selections. Before 2020 those "
          f"shares were {none_b:.0%} and {few_b:.0%}: about the same. So it isn't that role players now score 40; "
          f"it's that there are more good scorers, and each star accounts for fewer of the games."
          + (" The non-All-Stars doing it lately: " + ", ".join(f"{n} ({c})" for n, c in who_none.head(5).items()) + "."
             if len(who_none) else ""))
        blocks.append({"type": "figure", "title": "Who scores 40: All-Star selections at the time of the game",
                       "chart": {"type": "bars", "unit": "% of 40-point games", "highlight": 1,
                                 "items": [{"label": "None, before 2020", "tick": "None, before", "value": round(none_b * 100)},
                                           {"label": "None, last 5 seasons", "tick": "None, lately", "value": round(none_l * 100)},
                                           {"label": "1-2, before 2020", "tick": "1-2, before", "value": round(few_b * 100)},
                                           {"label": "1-2, last 5 seasons", "tick": "1-2, lately", "value": round(few_l * 100)}]},
                       "caption": "Each 40-point game's scorer, by how many All-Star teams he had made up to that season."})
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
    return {"id": "forty_point_games", "kicker": "Scoring", "title": "Who gets to score 40?", "thumb": "chart",
            "banner": {"big": f"{r_players:.0f}", "small": f"different players a season score 40 now, against {b_players:.0f} before 2020"},
            "headline": headline, "detail": detail, "ask": "Who has the most 40-point games this season?",
            "chart": chart, "article": {"dek": dek, "blocks": blocks, "method": method}}


def _breakout_finding(conn):
    """Who is scoring a lot more than last season, and why: each jump split
    into more minutes, more shots and better shooting (engine/breakout.py)."""
    from engine import breakout as B
    rows = B.league(conn, limit=6)
    if len(rows) < 3:
        return None
    top = rows[0]
    reasons = [B.main_reason(r["split"]) for r in rows]
    shots = reasons.count("more shots")
    headline = (f"{top['player']} has gone from {top['then']['pts']:.1f} to {top['now']['pts']:.1f} points a game. "
                f"Most of this season's big jumps come from {'more shots, not better shooting' if shots >= len(rows) / 2 else 'a mix of minutes, shots and shooting'}.")
    detail = ("Each jump splits into three parts: more minutes, more shots per minute (a bigger role) and more "
              "points per shot (better shooting). " + "; ".join(
                  f"{r['player']}: {r['then']['pts']:.1f} to {r['now']['pts']:.1f}, mostly {B.main_reason(r['split'])}" for r in rows[:4]) + ".")
    chart = {"type": "bars", "unit": "points a game gained", "highlight": 0,
             "items": [{"label": r["player"], "tick": r["player"].split()[-1], "value": round(r["jump"], 1)} for r in rows]}
    blocks = []
    P = lambda t: blocks.append({"type": "p", "text": t})
    Hd = lambda t: blocks.append({"type": "h", "text": t})
    P(f"{top['player']} scored {top['then']['pts']:.1f} points a game last season. This season it's "
      f"{top['now']['pts']:.1f}, the biggest jump among players with {B.MIN_GAMES_NOW}+ games this season and "
      f"{B.MIN_GAMES_THEN}+ last season.")
    Hd("Three ways to score more")
    P("Points a game is minutes, times shots per minute, times points per shot (a shot here is a field-goal attempt "
      "or a trip to the line). So a scorer who suddenly scores more is either playing more, shooting more often, "
      "or making more of his shots. Splitting each jump that way says which.")
    blocks.append({"type": "figure", "title": "Points a game, last season and this season",
                   "chart": {"type": "pairs", "then": "last season", "now": "this season", "shared": True,
                             "items": [{"label": r["player"], "then": round(r["then"]["pts"], 1), "now": round(r["now"]["pts"], 1)}
                                       for r in rows]},
                   "caption": f"Players with {B.MIN_GAMES_NOW}+ games this season and {B.MIN_GAMES_THEN}+ last season, scoring 15+ now."})
    for r in rows[:4]:
        sp, now, then = r["split"], r["now"], r["then"]
        Hd(r["player"])
        bits = {"volume": f"{then['fga']:.1f} shots a game last season, {now['fga']:.1f} now (free throws {then['fta']:.1f} to {now['fta']:.1f})",
                "minutes": f"{then['min']:.1f} minutes a game last season, {now['min']:.1f} now",
                "efficiency": f"true shooting {then['ts']:.1%} last season, {now['ts']:.1%} now"}
        main = max(sp, key=lambda k: sp[k])
        P(f"{then['pts']:.1f} to {now['pts']:.1f} points a game, mostly {B.main_reason(sp)}: {bits[main]}. "
          f"Of the jump: more shots per minute {sp['volume']:.0%}, more minutes {sp['minutes']:.0%}, points per shot {sp['efficiency']:.0%}.")
    method = [{"title": "The split", "text": "Points a game = minutes × shots per minute × points per shot, with shots = "
                                              "FGA + 0.44 × FTA. Each part's share of the jump is its share of the change "
                                              "in log terms, so the three add up to 100% (a part can be negative)."},
              {"title": "Who counts", "text": f"{B.MIN_GAMES_NOW}+ games this season, {B.MIN_GAMES_THEN}+ last season, "
                                              "15+ points a game now. Regular season, from box scores."}]
    return {"id": "breakouts", "subject": top["player"], "subjects": [r["player"] for r in rows],
            "kicker": "Breakouts", "title": "Who's breaking out, and how?",
            "banner": {"big": f"{top['then']['pts']:.1f} → {top['now']['pts']:.1f}", "small": f"{top['player']}: points a game, last season to this one"},
            "headline": headline, "detail": detail, "ask": f"Is {top['player']} breaking out?", "chart": chart,
            "article": {"dek": f"{top['player']}'s jump is {B.main_reason(top['split'])}; the method splits every jump the same way.",
                        "blocks": blocks, "method": method}}


FACTOR_DOING = {"orb": "rebound", "efg": "shoot", "tov": "take care of the ball", "ftr": "get to the line"}
FACTOR_LABEL = {"efg": "Shooting", "tov": "Turnovers", "orb": "Rebounding", "ftr": "Free throws"}
_costs = lambda k: "cost" if k in ("tov", "ftr") else "costs"     # "turnovers cost", "shooting costs"


def _paradox_finding(conn):
    """A team great at one thing and losing anyway: each of the four factors in
    points a game against an average team shows what the strength is worth and
    what outweighs it (engine/team_profile.py point_values)."""
    from engine import champions, team_profile as TP
    d = TP.game_factors(conn)
    if d.empty:
        return None
    best = None
    for team in d["team"].unique():
        v = TP.point_values(d, team)
        if not v or v["games"] < 15 or v["margin"] > -2:
            continue
        k, top = max(((k, x["total"]) for k, x in v["factors"].items()), key=lambda kv: kv[1])
        if top < 2.5:
            continue
        score = top - v["margin"]
        from engine import marquee as M
        if team in M.TEAMS:
            score *= 1.3          # the teams most people follow come first when they qualify
        if not best or score > best[0]:
            best = (score, team, k, v)
    if not best:
        return None
    _, team, k, v = best
    nick = champions.team_name(champions.team_names(conn), team, CURRENT_SEASON).split()[-1]
    f = v["factors"]
    w, l = v["record"]
    worst = sorted(((kk, x["total"]) for kk, x in f.items() if kk != k), key=lambda kv: kv[1])
    fmt = lambda x: f"{x:+.1f}"
    lost = [kk for kk, x in worst if x < -0.5]
    headline = (f"{FACTOR_LABEL[k]} is worth about {fmt(f[k]['total'])} points a game to the {nick}; "
                + ", ".join(f"{FACTOR_LABEL[kk].lower()} {_costs(kk)} {abs(f[kk]['total']):.1f}" for kk in lost[:2]) + ".")
    chart = {"type": "diverging", "unit": "points a game",
             "items": [{"label": FACTOR_LABEL[kk], "value": round(float(x["total"]), 1),
                        "note": f"own offense {fmt(x['offense'])}, defense {fmt(x['defense'])}"}
                       for kk, x in sorted(f.items(), key=lambda kv: -kv[1]["total"])]}
    battle = TP.battle(TP.team_report(conn, team, d), TP.FACTOR_BATTLE.get(k, k))
    blocks = []
    P = lambda t: blocks.append({"type": "p", "text": t})
    Hd = lambda t: blocks.append({"type": "h", "text": t})
    P(f"The {nick} are {w}-{l}, outscored by {-v['margin']:.1f} points a game. They are also one of the league's best at one "
      f"of the four things that decide games: they {FACTOR_DOING[k]} well.")
    if battle:
        P(f"It shows up in the results: they're {TP.record_text(battle)}.")
    Hd("Every edge in points")
    P("Basketball comes down to four things: making shots, not turning the ball over, getting offensive rebounds and "
      "getting to the line. Each can be counted in points a game, on both ends, against an average team: "
      "a better shooting percentage on the same shots, possessions kept or lost, second chances, free throws.")
    blocks.append({"type": "figure", "title": f"The {nick}' four factors, in points a game against an average team",
                   "chart": chart, "caption": "Own offense and defense together; hover a bar for the split."})
    Hd(f"Why {FACTOR_LABEL[k].lower()} isn't enough")
    P(f"{FACTOR_LABEL[k]} adds about {fmt(f[k]['total'])} a game ({fmt(f[k]['offense'])} on offense, {fmt(f[k]['defense'])} on "
      f"defense). But " + "; ".join(f"{FACTOR_LABEL[kk].lower()} {_costs(kk)} {abs(f[kk]['total']):.1f} ({fmt(f[kk]['offense'])} from their own "
                                    f"offense, {fmt(f[kk]['defense'])} on defense)" for kk in lost) + ".")
    P(f"Together the four come to about {fmt(v['explained'])} a game; their actual margin is {fmt(v['margin'])}. The estimate "
      "isn't exact (the pieces overlap, and close games break either way), but it shows the balance: the strength is real, "
      "and smaller than what it's up against.")
    method = [{"title": "Points from each factor", "text": "Shooting: effective FG% above league average × field-goal attempts × 2. "
                                                           "Turnovers: turnover rate below average × plays × the league's points per play. "
                                                           "Rebounding: offensive-rebound rate above average × rebound chances × points per play. "
                                                           "Free throws: free throws made per shot above average × shots. Defense is the same "
                                                           "from the opponents' side. This season's box scores."}]
    return {"id": "team_paradox", "subject": team, "subjects": [team], "kicker": "Teams",
            "banner": {"big": f"{fmt(f[k]['total'])} / {fmt(min(x['total'] for x in f.values()))}",
                       "small": f"The {nick}: points a game from {FACTOR_LABEL[k].lower()}, and from {FACTOR_LABEL[min(f, key=lambda kk: f[kk]['total'])].lower()}"},
            "title": f"Why can't the {nick} win when they {FACTOR_DOING[k]} so well?",
            "headline": headline, "detail": f"The {nick} are {w}-{l}. " + headline, "ask": f"What do the {nick} struggle with?",
            "chart": chart, "article": {"dek": headline, "blocks": blocks, "method": method}}


# legends and the nights they didn't: (player id, stat, threshold, what he
# did those nights, the short form, the stat's noun)
NIGHTS_WITHOUT = [
    (2544, "pts", 10, "scored fewer than 10 points", "under 10 points", "points"),
    (201939, "fg3a", 1, "didn't attempt a three", "without a three-point attempt", "three-point attempts"),
    (76375, "reb", 10, "grabbed fewer than 10 rebounds", "under 10 rebounds", "rebounds"),
    (893, "pts", 10, "scored fewer than 10 points", "under 10 points", "points"),
    (201142, "pts", 10, "scored fewer than 10 points", "under 10 points", "points"),
    (78049, "reb", 10, "grabbed fewer than 10 rebounds", "under 10 rebounds", "rebounds"),
    (76003, "pts", 10, "scored fewer than 10 points", "under 10 points", "points"),
    (77142, "ast", 5, "had fewer than 5 assists", "under 5 assists", "assists"),
]


def _nights_without_finding(conn):
    """Fun facts: how seldom the greats fell short of their own floor. LeBron
    under 10 points, Wilt and Russell under 10 rebounds, Curry without even a
    three-point attempt: how many times, the longest run without it, and the
    last time (with the minutes he played that night)."""
    items = []
    for pid, stat, th, words, short_form, noun in NIGHTS_WITHOUT:
        try:
            g = pd.read_sql(f"SELECT player_name, game_date, matchup, min, {stat} AS v FROM games "
                            "WHERE player_id = ? AND min > 0", conn, params=[pid])
        except Exception:
            continue
        g = g.dropna(subset=["v"])
        if len(g) < 300:
            continue
        g["d"] = pd.to_datetime(g["game_date"], format="mixed")
        g = g.sort_values("d")
        below = g[g["v"] < th]
        run = best = 0
        for v in g["v"]:
            run = run + 1 if v >= th else 0
            best = max(best, run)
        cur = 0
        for v in reversed(list(g["v"])):
            if v >= th:
                cur += 1
            else:
                break
        last = below.iloc[-1] if len(below) else None
        items.append({"name": g["player_name"].iloc[0], "words": words, "short": short_form, "noun": noun,
                      "stat": stat, "th": th, "n": len(below), "games": len(g),
                      "best": best, "current": cur, "active": g["d"].max().year >= int(CURRENT_SEASON[:4]),
                      "last": None if last is None else {"date": last["d"], "matchup": last["matchup"],
                                                         "v": int(last["v"]), "min": float(last["min"] or 0)}})
    if len(items) < 4:
        return None
    items.sort(key=lambda i: i["n"] / i["games"])
    first = items[0]
    surname = lambda n: n.split()[-1]
    headline = (f"{first['name']}: {first['n']} games of {first['games']:,} {first['short']}. "
                + "; ".join(f"{i['name'].split()[-1]}, {i['n']} {i['short']}" for i in items[1:4]) + ".")
    chart = {"type": "bars", "unit": "nights", "highlight": 0,
             "items": [{"label": f"{i['name']}, {i['short']}", "tick": surname(i["name"]), "value": i["n"],
                        "note": f"{i['n']} of {i['games']:,} games"} for i in items]}
    blocks = []
    P = lambda t: blocks.append({"type": "p", "text": t})
    Hd = lambda t: blocks.append({"type": "h", "text": t})
    P("Every great player has a floor, a number he almost always reaches. Here's how seldom the greats fell below theirs: "
      "the nights they didn't, the longest stretch without one, and the last time it happened.")
    blocks.append({"type": "figure", "title": "Nights below their own floor, whole careers", "chart": chart,
                   "caption": "Regular-season games played, from box scores."})
    for i in items:
        Hd(f"{i['name']}: {i['n']} times in {i['games']:,} games")
        text = f"{i['name']} {i['words']} {i['n']} times. His longest run without it: {i['best']:,} straight games"
        if i["active"] and i["current"] >= 50:
            text += f", and the current one is at {i['current']:,}"
        text += "."
        if i["last"]:
            L = i["last"]
            where = L["matchup"].replace(" vs. ", " against ").replace(" @ ", " at ")
            short = L["min"] and L["min"] < 20
            text += (f" The last time: {L['date'].strftime('%B')} {L['date'].day}, {L['date'].year} ({where}), "
                     f"{L['v']} {i['noun'] if L['v'] != 1 else i['noun'][:-1]} in {L['min']:.0f} minutes"
                     + (", a night cut short" if short else "") + ".")
        P(text)
    method = [{"title": "Counting", "text": "Every regular-season game each player appeared in, from box scores (Wilt's and "
                                            "Russell's rebounds back to their first seasons). The longest run counts games "
                                            "he played, in order."}]
    return {"id": "nights_without", "subjects": [i["name"] for i in items],
            "kicker": "Fun facts", "title": "The nights they didn't",
            "banner": {"big": f"{first['n']} of {first['games']:,}", "small": f"{first['name']} games {first['short']}"},
            "headline": headline, "detail": headline, "ask": "LeBron James longest streak of 10-point games",
            "chart": chart, "article": {"dek": "LeBron under 10 points, Wilt under 10 rebounds, Curry without a single three-point try: how seldom the greats fell short.",
                                        "blocks": blocks, "method": method}}


def _watch_why(conn, f):
    """The analysis behind one star-watch find: why a player is up, down, hot
    or cold (minutes, shots, efficiency), how much time he's missed, or what a
    team is doing differently."""
    from engine import breakout as B, roster, team_profile as TP
    kind = f["kind"]
    try:
        if kind in ("up", "down", "hot", "cold", "shooting"):
            pid = next((p["id"] for p in roster.get_players() if p["full_name"] == f["subject"]), None)
            if pid is None:
                return ""
            b = B.player(conn, pid)
            if not b:
                return ""
            now, then, l10 = b["now"], b["then"], b["last10"]
            if kind in ("hot", "cold", "shooting"):
                then, now = now, l10        # the season against his last ten
                lbl = "for the season"
            else:
                lbl = b["then_label"]
            sp = B.split(then, now)
            names = {"minutes": f"minutes ({then['min']:.1f} {lbl}, {now['min']:.1f} now)",
                     "volume": f"shots ({then['fga']:.1f} a game {lbl}, {now['fga']:.1f} now; free throws {then['fta']:.1f} to {now['fta']:.1f})",
                     "efficiency": f"efficiency (true shooting {then['ts']:.1%} {lbl}, {now['ts']:.1%} now)"}
            order = sorted(sp, key=lambda k: -abs(sp[k]))
            main = order[0]
            up = now["pts"] > then["pts"]
            out = (f"Why: mostly {'more' if up == (sp[main] > 0) else 'fewer'} " if main != "efficiency" else "Why: mostly ") \
                + (names[main] if main != "efficiency" else
                   f"{'better' if now['ts'] > then['ts'] else 'worse'} shooting ({names['efficiency'][12:-1]})") + "."
            second = [k for k in order[1:] if abs(sp[k]) >= 0.2]
            if second:
                out += " Also " + names[second[0]] + "."
            held = [k for k in order[1:] if abs(sp[k]) < 0.1]
            if "efficiency" in held:
                out += f" His efficiency has held ({now['ts']:.1%} true shooting)."
            return out
        if kind == "missing":
            from engine.handlers import availability
            a = availability({"player": f["subject"]})
            past = a["table"][a["table"]["season"] != CURRENT_SEASON]
            if len(past):
                total, sched = int(past["missed"].sum()), int(past["team_games"].sum())
                whole = past[past["gp"] == 0]["season"].tolist()
                longest = past[past["gp"] > 0]["longest_out"].max() if (past["gp"] > 0).any() else 0
                return (f"Before this season he'd missed {total} of {sched} team games ({total / sched:.0%})"
                        + (f", including all of {' and '.join(whole)}" if whole else "")
                        + (f"; his longest stretch out otherwise was {int(longest)} straight" if longest >= 5 else "") + ".")
            return ""
        if kind in ("streak", "swing"):
            team = f.get("team")
            d_now = TP.game_factors(conn)
            v_now = TP.point_values(d_now, team)
            if kind == "swing":
                y = int(CURRENT_SEASON[:4]) - 1
                d_then = TP.game_factors(conn, f"{y}-{str(y + 1)[-2:]}")
                v_then = TP.point_values(d_then, team)
                if not v_now or not v_then:
                    return ""
                names = {"efg": "shooting", "tov": "turnovers", "orb": "rebounding", "ftr": "free throws"}
                change = {k: v_now["factors"][k]["total"] - v_then["factors"][k]["total"] for k in names}
                k = max(change, key=lambda kk: abs(change[kk]))
                return (f"Why: the biggest change is {names[k]}, worth {v_then['factors'][k]['total']:+.1f} points a game "
                        f"against an average team last season and {v_now['factors'][k]['total']:+.1f} now. Point margin: "
                        f"{v_then['margin']:+.1f} last season, {v_now['margin']:+.1f} now.")
            # a streak: the games in it against the rest of the season
            mine = d_now[d_now["team"] == team].copy()
            if mine.empty:
                return ""
            tg = pd.read_sql("SELECT game_id, game_date FROM team_games WHERE season = ? AND team = ?", conn,
                             params=[CURRENT_SEASON, team])
            tg["date"] = pd.to_datetime(tg["game_date"], format="mixed")
            mine = mine.merge(tg[["game_id", "date"]], on="game_id", how="left").sort_values("date")
            n = int(re.search(r"(\d+)", f["big"]).group(1)) if re.search(r"(\d+)", f.get("big", "")) else 5
            run, rest = mine.tail(n), mine.iloc[:-n]
            margin = lambda d: (d["pts"] - d["o_pts"]).mean()
            efg = lambda d: ((d["fgm"] + 0.5 * d["fg3m"]).sum() / d["fga"].sum())
            o_efg = lambda d: ((d["o_fgm"] + 0.5 * d["o_fg3m"]).sum() / d["o_fga"].sum())
            if len(rest) < 3:
                return ""
            return (f"During the streak: {margin(run):+.1f} points a game ({margin(rest):+.1f} before it); they've shot "
                    f"{efg(run):.1%} effective FG% ({efg(rest):.1%} before) and held opponents to {o_efg(run):.1%} "
                    f"({o_efg(rest):.1%} before).")
    except Exception:
        return ""
    return ""


def _watch_finding(conn):
    """Watching the stars: the newsworthy things about the league's biggest
    names right now (engine/marquee.py), each explained: why a player is up or
    down, how much time he's missed, what a team is doing differently."""
    from engine import marquee as M
    finds = M.scan(conn)
    if len(finds) < 3:
        return None
    pairs = [f for f in finds if "then" in f][:4]
    chart = ({"type": "pairs", "then": "before", "now": "now", "shared": True,
              "items": [{"label": f"{f['subject']} ({f['then_label']} → {f['now_label']})", "then": f["then"], "now": f["now"]}
                        for f in pairs]} if pairs else None)
    blocks = [{"type": "p", "text": "A running watch on the players and teams most people follow: who's hot or cold, "
                                    "who's up or down on last season, who's missing time, and which big teams are on "
                                    "a run or a slide, each with what's behind it. It updates through the day."}]
    if chart:
        blocks.append({"type": "figure", "title": "Points a game, before and now", "chart": chart,
                       "caption": "Last season against this one, or the season against the last 10 games."})
    for f in finds:
        blocks.append({"type": "h", "text": f["subject"]})
        why = _watch_why(conn, f)
        blocks.append({"type": "p", "text": f["headline"] + (" " + why if why else "")})
    card_chart = chart or {"type": "bars", "unit": "", "items": []}
    return {"id": "star_watch", "subjects": [f.get("team") or f["subject"] for f in finds],
            "kicker": "Watching", "title": "What's going on with the stars",
            "banner": {"big": finds[0].get("big", finds[0]["subject"]), "small": finds[0].get("small", finds[0]["headline"])},
            "headline": finds[0]["headline"], "detail": " ".join(f["headline"] for f in finds[1:3]),
            "ask": finds[0]["ask"], "chart": card_chart,
            "article": {"dek": "The players and teams most people follow, scanned for anything worth knowing, and why.",
                        "blocks": blocks, "method": [{"title": "Who's watched", "text": "A hand-picked list of about 30 "
                            "players and 14 teams (engine/marquee.py). Hot or cold: last 10 games against the season, 4+ "
                            "points a game or 6+ points of true shooting apart. Up or down: 4+ points a game on last season. "
                            "Missing time: 8+ team games, or the last 4. Teams: 5+ straight, or win % 20 points off last season. "
                            "The why: points a game split into minutes, shots and efficiency; for teams, the four factors in "
                            "points a game."}]}}


def _touch_finding(conn):
    """Will a young shooter's jumper come around? Free-throw percentage is the
    scouts' tell for touch: for everyone since 1998-99, early three-point and
    free-throw percentage (first two seasons) against three-point percentage
    in seasons 4-7, a simple fit, the closest early profiles and what became
    of them, and where this season's misses come from (corner or above the
    break). The subject: the young player whose free throws most outrun his
    threes (Cooper Flagg when this was written)."""
    import numpy as np
    g = pd.read_sql("SELECT player_id, player_name, season_id, SUM(fg3m) m, SUM(fg3a) a, SUM(ftm) fm, SUM(fta) fa "
                    "FROM games WHERE season_id >= '21998' GROUP BY player_id, season_id", conn)
    if g.empty:
        return None
    g = g.sort_values(["player_id", "season_id"])
    g["n"] = g.groupby("player_id").cumcount() + 1
    first = pd.read_sql("SELECT player_id, MIN(season_id) s FROM games GROUP BY player_id", conn).set_index("player_id")["s"]
    g = g[g["player_id"].map(first) >= "21998"]
    early = g[g["n"] <= 2].groupby(["player_id", "player_name"])[["m", "a", "fm", "fa"]].sum()
    e = early[(early["a"] >= 150) & (early["fa"] >= 120)].copy()
    e["p3"], e["ft"] = e["m"] / e["a"], e["fm"] / e["fa"]
    e = e.reset_index()
    now_sid = "2" + CURRENT_SEASON[:4]
    late = g[(g["n"] >= 4) & (g["n"] <= 7) & (g["season_id"] < now_sid)].groupby("player_id")[["m", "a"]].sum()
    t = e.merge(late.rename(columns={"m": "lm", "a": "la"}), on="player_id")
    t = t[t["la"] >= 200].copy()
    if len(t) < 100:
        return None
    t["lp3"] = t["lm"] / t["la"]
    X = np.c_[np.ones(len(t)), t["p3"], t["ft"]]
    w = np.linalg.lstsq(X, t["lp3"], rcond=None)[0]
    sd = float((t["lp3"] - X @ w).std())
    # the subject: a young player in his first two or three seasons now
    young = g[g["season_id"] == now_sid][["player_id"]].merge(g.groupby("player_id")["n"].max().reset_index(), on="player_id")
    young = young[young["n"] <= 3]["player_id"]
    cand = e[e["player_id"].isin(young) & (e["p3"] <= 0.33) & (e["ft"] >= 0.80)].copy()
    if cand.empty:
        return None
    from engine import marquee as M
    cand["gap"] = cand["ft"] - cand["p3"]
    cand["star"] = cand["player_name"].isin(M.PLAYERS)       # the names people follow first
    f = cand.sort_values(["star", "gap"], ascending=False).iloc[0]
    pred = float(w[0] + w[1] * f["p3"] + w[2] * f["ft"])
    t["dist"] = np.sqrt(((t["p3"] - f["p3"]) / 0.03) ** 2 + ((t["ft"] - f["ft"]) / 0.05) ** 2)
    comps = t.sort_values("dist").head(8)
    improved = int((comps["lp3"] > comps["p3"]).sum())
    corr3, corrft = float(t["p3"].corr(t["lp3"])), float(t["ft"].corr(t["lp3"]))
    same = t[(t["p3"] <= f["p3"] + 0.015) & (t["ft"] >= f["ft"] - 0.01)]
    name = f["player_name"]
    last = [w_ for w_ in name.split() if w_.rstrip(".") not in ("Jr", "Sr", "II", "III", "IV")][-1]
    # where this season's threes come from
    zones = ""
    try:
        from engine import shots as S
        sh, _ = S.load(conn, int(f["player_id"]), CURRENT_SEASON)
        th = sh[sh["shot_type"].astype(str).str.startswith("3")]
        corner = th[th["zone_basic"].str.contains("Corner", na=False)]
        atb = th[th["zone_basic"] == "Above the Break 3"]
        if len(atb) >= 20:
            zones = (f"This season the misses are mostly above the break: {int(atb['made'].sum())} of {len(atb)} "
                     f"({atb['made'].mean():.0%}), against {int(corner['made'].sum())} of {len(corner)} from the corners.")
    except Exception:
        pass
    pct = lambda v: f"{v:.1%}"
    headline = (f"{name} has made {pct(f['p3'])} of his threes but {pct(f['ft'])} of his free throws. Players with that "
                f"early profile have tended to become average shooters: about {pct(pred)} from three in their fourth to "
                f"seventh seasons.")
    chart = {"type": "pairs", "then": "first 2 seasons", "now": "seasons 4-7", "shared": True,
             "items": [{"label": f"{r.player_name} (FT {r.ft:.0%})", "then": round(r.p3 * 100, 1), "now": round(r.lp3 * 100, 1)}
                       for r in comps.itertuples()]}
    blocks = []
    P = lambda x: blocks.append({"type": "p", "text": x})
    Hd = lambda x: blocks.append({"type": "h", "text": x})
    P(f"{name} has made {int(f['m'])} of {int(f['a'])} threes over his first two seasons ({pct(f['p3'])}), well below the "
      f"league average. He has also made {int(f['fm'])} of {int(f['fa'])} free throws ({pct(f['ft'])}). The second number "
      f"may say more about the first than the first does.")
    Hd("Why free throws matter")
    P(f"Scouts read free-throw shooting as a sign of touch: the same motion, no defender, every time. Among {len(t)} players "
      f"since 1998-99 with enough attempts, early three-point percentage tracks later three-point percentage (correlation "
      f"{corr3:.2f}), and early free-throw percentage does too ({corrft:.2f}). It adds to the first: of two players with the same "
      f"early three-point percentage, the better free-throw shooter tended to shoot threes better later.")
    if len(same) == 0:
        P(f"His combination is rare: no player in that group shot {pct(f['p3'])} or worse from three early while making "
          f"{pct(f['ft'] - 0.01)} or more at the line.")
    Hd("Who started like this")
    P(f"The closest early profiles, and what they shot from three in seasons 4 to 7: " + "; ".join(
        f"{r.player_name}, {pct(r.p3)} to {pct(r.lp3)}" for r in comps.itertuples()) + f". {improved} of {len(comps)} improved.")
    blocks.append({"type": "figure", "title": "Three-point %, first two seasons and seasons 4-7", "chart": chart,
                   "caption": "The players whose first two seasons looked most like his, by three-point and free-throw percentage."})
    Hd("What it adds up to")
    P(f"Fitting later three-point percentage to both early numbers gives {last} about {pct(pred)} in his fourth to seventh "
      f"seasons, give or take about {sd * 100:.1f} points: around league average, not a liability, not yet a weapon."
      + (" " + zones if zones else ""))
    method = [{"title": "The fit", "text": f"Three-point % in seasons 4-7 (200+ attempts) = {w[0]:.3f} + {w[1]:.3f} × early 3P% + "
                                           f"{w[2]:.3f} × early FT%, over {len(t)} players whose careers began in 1998-99 or later "
                                           "(first two seasons: 150+ threes and 120+ free throws). Comparables: nearest by early "
                                           "3P% and FT%, scaled by 3 and 5 points."}]
    return {"id": "touch", "subject": name, "subjects": [name], "kicker": "This season",
            "title": f"Will {name}'s jumper come around?",
            "banner": {"big": f"{f['p3']:.1%} → {pred:.1%}", "small": f"{last} from three: now, and what his free throws predict"},
            "headline": headline, "detail": headline, "ask": f"{name} shooting",
            "chart": chart, "article": {"dek": headline, "blocks": blocks, "method": method}}


NO_THREE = [893, 201939, 1495, 1449, 406, 2544, 77142, 201142, 78049, 76003, 977, 76375]


def _no_three_finding(conn):
    """Jordan's teams went years without losing three in a row: the longest
    such stretch for each great (inside seasons, games he played), and how
    improbable it was for teams that good (engine/streaks.py)."""
    from engine import streaks as S
    rows = []
    for pid in NO_THREE:
        try:
            g = pd.read_sql("SELECT player_name, game_date, season_id AS season, wl FROM games "
                            "WHERE player_id = ? AND wl IN ('W', 'L')", conn, params=[pid])
        except Exception:
            continue
        if len(g) < 300:
            continue
        g["date"] = pd.to_datetime(g["game_date"], format="mixed")
        g = g.sort_values("date").reset_index(drop=True)
        r = S.no_three_run(g)
        r["name"] = g["player_name"].iloc[0]
        rows.append(r)
    mj = next((r for r in rows if r["name"] == "Michael Jordan"), None)
    if not mj or len(rows) < 5:
        return None
    rows.sort(key=lambda r: -r["games"])
    odds = lambda c: f"1 in {1 / c:,.0f}" if c > 0 else "never"
    yr = lambda d: f"{d.strftime('%b')} {d.year}"
    rarer = [r for r in rows if r["chance"] < mj["chance"] and r["name"] != mj["name"]]
    twist = min(rarer, key=lambda r: r["chance"]) if rarer else None
    headline = (f"Michael Jordan played {mj['games']} straight games without his team losing three in a row "
                f"({yr(mj['start'])} to {yr(mj['end'])}). For teams that won {mj['win_pct']:.0%} of the time, "
                f"the chance was about {odds(mj['chance'])}.")
    chart = {"type": "bars", "unit": "games", "highlight": 0,
             "items": [{"label": r["name"], "tick": r["name"].split()[-1], "value": r["games"],
                        "note": f"{yr(r['start'])} to {yr(r['end'])}, {r['win_pct']:.0%} wins, chance {odds(r['chance'])}"}
                       for r in rows[:8]]}
    blocks = []
    P = lambda t: blocks.append({"type": "p", "text": t})
    Hd = lambda t: blocks.append({"type": "h", "text": t})
    P(f"From {yr(mj['start'])} to {yr(mj['end'])}, across {mj['seasons']} seasons and two retirements, Michael Jordan's "
      f"teams never lost three games in a row in games he played: {mj['games']} straight. A slump of three is ordinary; "
      f"even great teams have a few every season.")
    Hd("How unlikely was it?")
    P(f"His teams won {mj['win_pct']:.0%} of those games. Treat each game as a coin weighted that way (season by "
      f"season, since the Bulls were better some years than others) and count how often a team that good gets "
      f"through that many games without three straight losses. The answer is about {odds(mj['chance'])}.")
    blocks.append({"type": "figure", "title": "Longest stretch without losing three straight, games he played",
                   "chart": chart, "caption": "Regular season, within a season (a skid across a season break, an injury "
                                              "or a retirement isn't three games in a row). Hover a bar for the chance."})
    if twist:
        Hd(f"The surprise: {twist['name']}")
        P(f"{twist['name']}'s teams went {twist['games']} games without losing three straight ({yr(twist['start'])} to "
          f"{yr(twist['end'])}), winning {twist['win_pct']:.0%} of them. Because they won a little less often than "
          f"Jordan's Bulls, getting through that many games was even less likely: about {odds(twist['chance'])}.")
    Hd("Everyone else")
    P("; ".join(f"{r['name']}: {r['games']} games ({odds(r['chance'])})" for r in rows if r is not mj and r is not twist) + ".")
    method = [{"title": "The chance", "text": "For each season in the stretch, the exact chance that a team winning that "
                                              "season's share of games plays that many without three straight losses "
                                              "(a dynamic program over the current losing run), multiplied across seasons. "
                                              "It treats games as independent, which real teams aren't quite; "
                                              "it's a yardstick, not a precise probability."}]
    return {"id": "no_three", "subjects": [r["name"] for r in rows], "kicker": "Streaks",
            "title": "Jordan never lost three straight. How unlikely was that?",
            "banner": {"big": f"{mj['games']}", "small": f"straight Jordan games without three losses in a row"},
            "headline": headline, "detail": headline, "ask": "Michael Jordan record",
            "chart": chart, "article": {"dek": headline, "blocks": blocks, "method": method}}


# three tags, so the cards read as a set: what's happening now, how the game
# has changed, and the record books
CHRISTMAS_WINDOW = ((12, 10), (1, 3))      # the story runs from Dec 10 to Jan 3
FIVE_GAMES = 2008                           # the first Christmas with five games, every year since


def _christmas_finding(conn, today=None):
    """Finalists who had no Christmas game that season, Finals rematches on the
    day, and Christmas games that turned out to be the Finals (engine/christmas.py)."""
    from engine import christmas as X
    from engine import recap as R
    from engine.handlers import _nicks
    today = today or pd.Timestamp.now(tz="America/New_York")
    if not ((today.month, today.day) >= CHRISTMAS_WINDOW[0] or (today.month, today.day) <= CHRISTMAS_WINDOW[1]):
        return None
    f = X.facts(conn)
    if not f:
        return None
    nick = _nicks(conn)
    last = lambda r: f"{r['year'] - 1}-{str(r['year'])[-2:]}"
    done = [r for r in f["rematches"] if r["score"]]
    now = next((r for r in f["rematches"] if r["season"] == CURRENT_SEASON), None)
    if len(done) < 3:
        return None
    won = sum(r["champ_won"] for r in done)
    lately = [r for r in f["left_out"] if r["year"] >= FIVE_GAMES]
    years = int(CURRENT_SEASON[:4]) - FIVE_GAMES + (1 if f["slate"] else 0)
    blocks = []
    P = lambda t: blocks.append({"type": "p", "text": t})
    Hd = lambda t: blocks.append({"type": "h", "text": t})

    if now:
        c, o = nick(now["champ"], last(now)), nick(now["other"], last(now))
        nth = len(done) + (0 if now["score"] else 1)
        if now["score"]:
            w = c if now["champ_won"] else o
            P(f"The {w} won this year's Finals rematch on Christmas, {now['score']}. It was the {_nth(nth)} time June's two "
              f"finalists have met on the day.")
        else:
            P(f"The {o} and the {c} played for the title in June. They play again on Christmas, the {_nth(nth)} time the "
              f"league has put a Finals rematch on the day.")
        r = R.finals(conn, last(now))
        if r:
            name = lambda t: nick(t, r["season"])
            Hd("How June went")
            P(f"The {name(r['winner'])} won it {r['w']}-{r['l']}. " + " ".join(R.lines(r, name)))
    else:
        P(f"The league has put a rematch of June's Finals on Christmas {len(done)} times since {done[0]['year']}.")

    # that same season's finalists: were they on Christmas before anyone knew?
    recent = [r for r in f["unseen"] if r["year"] >= FIVE_GAMES]
    seasons = [x for x in f["seasons_done"] if int(x[:4]) >= FIVE_GAMES]
    early = [r for r in f["unseen"] if r["year"] < FIVE_GAMES]
    early_n = 2 * (len(f["seasons_done"]) - len(seasons))
    champs = [r for r in recent if r["role"] == "champion"]
    others = [r for r in recent if r["role"] != "champion"]
    named = lambda r: f"the {nick(r['team'], r['season'])} in {r['season']}"
    both = [x for x in seasons if sum(r["season"] == x for r in recent) == 2]
    Hd("Finalists the schedule missed")
    P(f"The Christmas games are picked before the season starts. Since {FIVE_GAMES}, when the league went to five every year, "
      f"{len(recent)} of {len(seasons) * 2} teams that reached the Finals had no Christmas game that same season.")
    if champs:
        P(f"{len(champs)} of them won the title: " + ", ".join(named(r) for r in champs) + "."
          + (" The runners-up: " + ", ".join(named(r) for r in others) + "." if others else ""))
    if both:
        P(f"In {' and '.join(both)}, neither finalist was on the schedule.")
    P(f"Before {FIVE_GAMES} it was common: {len(early)} of {early_n} finalists weren't on it.")
    chart = {"type": "bars", "unit": "finalists", "highlight": None,
             "items": [{"label": f"{d}s", "tick": f"{d}s", "value": sum(d <= r["year"] < d + 10 for r in f["unseen"])}
                       for d in range(1940, int(CURRENT_SEASON[:4]) + 1, 10)]}
    blocks.append({"type": "figure", "title": "Finalists with no Christmas game that season, by decade", "chart": chart,
                   "caption": "Two finalists a season. The 1998-99 season started after Christmas and isn't counted."})
    o = X.odds(conn)
    if o and o["top"][False]["teams"] >= 10 and o["top"][True]["teams"] >= 10:
        no, yes, any_ = o["top"][False], o["top"][True], o["all"][False]
        share = lambda r, k: f"{r[k] / r['teams']:.0%}"
        Hd("Can a snubbed team win it?")
        P(f"It happens, but not often. Take teams with a top-five record on Christmas morning. {no['teams']} of them had no game "
          f"that day: {no['finals']} reached the Finals ({share(no, 'finals')}) and {no['titles']} won the title "
          f"({share(no, 'titles')}). Of the {yes['teams']} that did play, {yes['finals']} reached the Finals "
          f"({share(yes, 'finals')}) and {yes['titles']} won ({share(yes, 'titles')}).")
        blocks.append({"type": "figure", "title": "Top-five teams on Christmas morning: how their season ended",
                       "chart": {"type": "pairs", "then": "no game", "now": "had a game", "shared": True,
                                 "items": [{"label": "Reached the Finals, %", "then": round(100 * no["finals"] / no["teams"]),
                                            "now": round(100 * yes["finals"] / yes["teams"])},
                                           {"label": "Won the title, %", "then": round(100 * no["titles"] / no["teams"]),
                                            "now": round(100 * yes["titles"] / yes["teams"])}]},
                       "caption": f"{o['seasons']} seasons since {FIVE_GAMES}, by record before December 25. Seasons that started "
                                  "around Christmas are left out."})
        P("That doesn't mean the game helps. The league picks teams it expects to be good, and a surprise start is more likely "
          f"to fade. Counting every team, good or bad, those without a game won {any_['titles']} titles in {any_['teams']} tries, "
          f"about 1 in {any_['teams'] / max(any_['titles'], 1):.0f}.")
        if o["snubbed"]:
            names = [f"the {nick(t, CURRENT_SEASON)}" for t in o["snubbed"]]
            P(f"This year's top-five {'team' if len(names) == 1 else 'teams'} without a game: {', '.join(names)}.")
    if lately:
        P(f"Teams coming off a Finals are easier to spot. Only {len(lately)} of {years * 2} were left off the next Christmas: "
          + " and ".join(f"the {nick(r['team'], r['last'])} in {r['year']}" for r in lately) + ".")

    Hd("Does the champion win again?")
    P(f"Not reliably. June's winner is {won}-{len(done) - won} in those rematches. Champions in general do better: they're "
      f"{f['champ_w']}-{f['champ_l']} on Christmas the season after a title, against anyone.")
    P("The rematches: " + "; ".join(
        f"{r['year']}, {nick(r['champ'] if r['champ_won'] else r['other'], last(r))} over "
        f"{nick(r['other'] if r['champ_won'] else r['champ'], last(r))} {r['score']}" for r in done) + ".")

    prev = [r for r in f["previews"]]
    if prev:
        wrong = [r for r in prev if not r["champ_won"]]
        Hd("Christmas as a preview")
        same = {frozenset((r["champ"], r["other"])) for r in prev}
        who = (f" All {len(prev)} were {nick(prev[0]['champ'], prev[0]['season'])} against "
               f"{nick(prev[0]['other'], prev[0]['season'])}, in " + ", ".join(str(r["year"]) for r in prev) + "."
               if len(same) == 1 else "")
        P(f"Only {len(prev)} Christmas games in {f['seasons']} seasons turned out to be that season's Finals.{who} "
          f"The team that won on Christmas lost the title in {len(wrong)} of the {len(prev)}.")

    method = [{"title": "Rematches", "text": "A Christmas game between the two teams from the Finals six months earlier, "
                                             "followed by franchise when a team has moved."},
              {"title": "Data", "text": f"{f['games']} games played on December 25 in {f['seasons']} seasons since "
                                        f"{f['first']}, and the last two teams in each season's playoffs."}]
    subjects = [now["champ"], now["other"]] if now else []
    title = "Which finalists did Christmas miss?"
    big, small = f"{len(recent)} of {len(seasons) * 2}", f"finalists since {FIVE_GAMES} had no Christmas game that season"
    headline = (f"{len(recent)} of {len(seasons) * 2} finalists since {FIVE_GAMES} weren't on that season's Christmas schedule"
                + (f", including {len(champs)} champions." if champs else "."))
    return {"id": "christmas", "subjects": subjects, "kicker": "Christmas", "title": title,
            "banner": {"big": big, "small": small}, "headline": headline, "detail": headline,
            "ask": "How many finalists didn't play on Christmas?", "chart": chart,
            "article": {"dek": headline, "blocks": blocks, "method": method}}


def _nth(n):
    from engine.upcoming import ordinal
    return ordinal(n)


def _expansion_finding(conn):
    """The Las Vegas story: how new teams and moved teams did in their first
    five years (engine/franchises.py)."""
    from engine import franchises as F
    new, moved = F.expansion(conn), F.relocated(conn)
    if len(new) < 10 or len(moved) < 10:
        return None
    n, m, before = F.by_year(new), F.by_year(moved), float(moved["before"].mean())
    pct = lambda v: f"{v:.0%}"
    wins = lambda v: f"{v * 82:.0f}"
    worst_l = int(new["l"].max())
    blocks = []
    P = lambda t: blocks.append({"type": "p", "text": t})
    Hd = lambda t: blocks.append({"type": "h", "text": t})
    best, worst = new.loc[new["win_pct"].idxmax()], new.loc[new["win_pct"].idxmin()]
    P(f"Las Vegas is getting an expansion team. The {len(new)} before it won {pct(n[0])} of their games in their first "
      f"season, about {wins(n[0])} wins in 82. The best start was the {best['season']} {best['team']}, {best['w']}-{best['l']}. "
      f"{int((new['l'] == worst_l).sum())} teams lost {worst_l}.")
    chart = {"type": "lines", "unit": "%", "x": [f"Year {i + 1}" for i in range(F.YEARS)],
             "series": [{"label": "Expansion", "values": [round(v * 100, 1) for v in n]},
                        {"label": "Relocated", "values": [round(v * 100, 1) for v in m]}]}
    blocks.append({"type": "figure", "title": "Games won in the first five seasons", "chart": chart,
                   "caption": f"Average of {len(new)} expansion teams and {len(moved)} moves to another city."})
    Hd("How long it takes")
    fast = new.dropna(subset=["winning"]).sort_values("winning")
    P(f"By year five they win {pct(n[-1])}, close to even. The typical expansion team first won more than it lost in year "
      f"{F.typical(new['winning'])} and first made the playoffs in year {F.typical(new['playoffs'])}. The quickest to a winning "
      f"record were the {fast.iloc[0]['team']}, in year {int(fast.iloc[0]['winning'])}; the slowest were the "
      f"{fast.iloc[-1]['team']}, in year {int(fast.iloc[-1]['winning'])}.")
    champs = new.dropna(subset=["title"]).sort_values("title")
    if len(champs):
        P(f"{len(champs)} of the {len(new)} franchises have won a title since, some after moving. The {champs.iloc[0]['team']} "
          f"needed {int(champs.iloc[0]['title'])} seasons. Nobody else did it in fewer than {int(champs.iloc[1]['title'])}.")
    Hd("Moving a team is different")
    P(f"A relocated team brings its roster, so it starts ahead: {pct(m[0])} in year one. But the move itself doesn't help "
      f"much. Those teams had won {pct(before)} the season before, and were at {pct(m[2])} in year three.")
    up = moved.assign(change=moved["y3"] - moved["before"]).dropna(subset=["change"]).sort_values("change")
    hi, lo = up.iloc[-1], up.iloc[0]
    P(f"It varies a lot. The {hi['team']} went from {pct(hi['before'])} in {hi['left']} to {pct(hi['y3'])} by year three. The "
      f"{lo['team']} went from {pct(lo['before'])} in {lo['left']} to {pct(lo['y3'])}.")
    method = [{"title": "Expansion", "text": "Teams added to the league since 1961. The four that came from the ABA in 1976 "
                                             "already existed, so they aren't counted."},
              {"title": "Relocated", "text": "Moves to another metro area since 1951. Moves within one, like the Nets to Brooklyn, "
                                             "aren't counted."},
              {"title": "Counting", "text": "Regular-season records by franchise, finished seasons only. Each average gives every "
                                            "team the same weight."}]
    return {"id": "expansion", "kicker": "History", "title": "What should Las Vegas expect?",
            "banner": {"big": wins(n[0]), "small": "wins in 82 for the average expansion team in its first season"},
            "headline": f"Expansion teams win {pct(n[0])} of their games in year one and {pct(n[-1])} by year five.",
            "detail": f"Relocated teams start at {pct(m[0])}.", "ask": "How do expansion teams do in their first season?",
            "chart": chart, "article": {"dek": f"New teams win {pct(n[0])} in year one and {pct(n[-1])} by year five. Moved teams "
                                               f"start better and don't gain much.", "blocks": blocks, "method": method}}


STORY_TAGS = {"touch": "This season", "star_watch": "This season", "breakouts": "This season", "team_paradox": "This season",
              "forty_point_games": "Trends", "stars_age": "Trends", "twenty_rebound_games": "Trends",
              "eight_three_games": "Trends", "no_three": "History", "nights_without": "History"}


def findings(conn):
    out = []
    # the timeliest first: the home page shows four
    builders = [
        _christmas_finding,         # December 10 to January 3 only
        _expansion_finding,
        _watch_finding,
        _breakout_finding,
        _touch_finding,
        _no_three_finding,          # the home page shows four: three timely, one from the record books
        _paradox_finding,
        _nights_without_finding,
        _forty_finding,
        _age_finding,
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
            f["image"] = image_for(f["id"], f.get("subject"))
            f["kicker"] = STORY_TAGS.get(f["id"], f["kicker"])
            out.append(f)
    return out
