"""How old are NBA players, and what's unusual about it now? The analysis
behind the "Are NBA stars getting older?" story.

It goes from the most basic statistic to the most telling one:
  1. the average age of All-NBA players and All-Stars (barely moves),
  2. the median and the upper quartile (also ordinary),
  3. the far end: the 90th percentile and the share of selections aged 35+
     (both at records),
  4. the league as a whole: who plays the minutes, by age.

Stars are compared in five-season windows (75 All-NBA selections a window
since 1988-89) because one season's 15 players is too few for a percentile.
The windows end at the latest season with selections and step back five
seasons at a time. Ages are on February 1 of each season.

    star_windows(df, grp) -> DataFrame, one row per window
    league_seasons(conn)  -> DataFrame, one row per season: minute-weighted age,
                             share of minutes by players 35+ and under 25
    story(conn)           -> {"title", "dek", "headline", "detail", "blocks", ...}
"""

import pandas as pd

from engine import awards

WINDOW = 5
OLD = 35          # "old for a star": no window before 2020 had more than 6% of All-NBA picks this old
YOUNG = 25
FIRST_YEAR = 1955  # earlier All-NBA teams are too few for a percentile
MIN_COVERAGE = 0.9  # league-wide seasons need birthdates for 90% of minutes


def _year(season):
    return int(str(season)[:4])


def _season_label(year):
    return f"{year}-{str(year + 1)[-2:]}"


def star_windows(df, grp, size=WINDOW, first_year=FIRST_YEAR, step=None):
    g = df[df["grp"] == grp].copy()
    if g.empty:
        return pd.DataFrame()
    g["y"] = g["season"].map(_year)
    last = g["y"].max()
    rows = []
    end = last
    while end - size + 1 >= first_year:
        w = g[(g["y"] > end - size) & (g["y"] <= end)]
        a = w["age"]
        old = w[a >= OLD]
        rows.append({
            "start": end - size + 1, "end": end,
            "label": f"{_season_label(end - size + 1)} to {_season_label(end)}",
            "tick": f"{end - size + 1}–{str(end + 1)[-2:]}",
            "n": len(a), "mean": a.mean(), "median": a.median(),
            "q75": a.quantile(.75), "q90": a.quantile(.9), "oldest": a.max(),
            "old_share": (a >= OLD).mean(), "young_share": (a < YOUNG).mean(),
            "old_players": old["player_name"].value_counts().index.tolist(),
            "old_count": len(old),
        })
        end -= step or size
    return pd.DataFrame(rows[::-1])


def league_seasons(conn):
    """Minute-weighted ages for every season with birthdates for most minutes."""
    try:
        t = pd.read_sql("SELECT s.season, s.player_id, s.min, b.birthdate FROM season_totals_all s "
                        "LEFT JOIN player_bio b USING (player_id) WHERE s.min > 0", conn)
    except Exception:
        return pd.DataFrame()
    t = t[t["season"].str.match(r"^\d{4}-\d{2}$", na=False)]
    born = pd.to_datetime(t["birthdate"], errors="coerce")
    ref = pd.to_datetime((t["season"].str[:4].astype(int) + 1).astype(str) + "-02-01")
    t["age"] = (ref - born).dt.days / 365.25
    rows = []
    for season, s in t.groupby("season"):
        known = s.dropna(subset=["age"])
        total = s["min"].sum()
        if not total or known["min"].sum() / total < MIN_COVERAGE:
            continue
        m = known["min"]
        rows.append({
            "season": season, "y": _year(season),
            "coverage": m.sum() / total,
            "age": (known["age"] * m).sum() / m.sum(),
            "old_share": m[known["age"] >= OLD].sum() / m.sum(),
            "young_share": m[known["age"] < YOUNG].sum() / m.sum(),
            "old_players": int((known["age"] >= OLD).sum()),
        })
    return pd.DataFrame(rows)


def _names(names, limit=4):
    names = list(names)
    if len(names) <= 1:
        return "".join(names)
    if len(names) > limit:
        return ", ".join(names[:limit]) + f" and {len(names) - limit} more"
    return ", ".join(names[:-1]) + " and " + names[-1]


def _pct(x):
    return f"{x * 100:.0f}%"


def _record(w, col, rolling=None):
    """(latest value, best earlier value, label of that earlier window). With
    rolling windows, "earlier" is any five-season stretch that ends before the
    latest window starts, so the record doesn't depend on where windows fall."""
    now = w.iloc[-1][col]
    prev = w.iloc[:-1]
    if rolling is not None:
        prev = rolling[rolling["end"] < w.iloc[-1]["start"]]
    best = prev.loc[prev[col].idxmax()]
    return now, best[col], best["label"]


def story(conn):
    df = awards.ages(conn)
    if df.empty:
        return None
    allnba = star_windows(df, "all_nba")
    stars = star_windows(df, "all_star")
    if len(allnba) < 6:
        return None
    now = allnba.iloc[-1]
    span = now["label"]
    mean_now, mean_best, mean_best_at = _record(allnba, "mean")
    q75_now, q75_best, q75_best_at = _record(allnba, "q75")
    rolling = star_windows(df, "all_nba", step=1)
    q90_now, q90_best, q90_best_at = _record(allnba, "q90", rolling)
    old_now, old_best, old_best_at = _record(allnba, "old_share", rolling)
    earlier = rolling[rolling["end"] < allnba.iloc[-1]["start"]]
    under5 = int((earlier["old_share"] < 0.05).sum())
    all_time_mean = df[df["grp"] == "all_nba"]["age"].mean()
    mean_lo = allnba.iloc[:-1]["mean"].min()

    # who is in the tail now, and how many players it took before
    tail = df[(df["grp"] == "all_nba") & (df["age"] >= OLD)].copy()
    tail["y"] = tail["season"].map(_year)
    recent_tail = tail[tail["y"] >= now["start"]]
    oldest = recent_tail.sort_values("age").iloc[-1] if len(recent_tail) else None
    before_tail = tail[tail["y"] < now["start"]]
    before_players = before_tail["player_name"].nunique()
    before_seasons = before_tail["season"].nunique()
    top_old = before_tail["player_name"].value_counts()
    nba = df[df["grp"] == "all_nba"].copy()
    nba["y"] = nba["season"].map(_year)
    best_w = allnba[allnba["label"] == q75_best_at].iloc[0]
    vets = nba[(nba["y"] >= best_w["start"]) & (nba["y"] <= best_w["end"]) & (nba["age"] >= 33)]
    q75_vets = vets["player_name"].value_counts().index.tolist()

    star_now = stars.iloc[-1] if len(stars) else None
    star_roll = star_windows(df, "all_star", step=1)
    star_old_best = (star_roll[star_roll["end"] < star_now["start"]]["old_share"].max()
                     if star_now is not None else None)

    league = league_seasons(conn)

    title = "Are NBA stars getting older?"
    headline = (f"Not on average. The change is at the far end: {_pct(old_now)} of All-NBA picks "
                f"from {span} were {OLD} or older. No earlier five-season stretch topped "
                f"{_pct(old_best)}.")
    dek = ("The average All-NBA player is the same age as ever, and the league is younger "
           "than it has been in decades. The peculiarity is at the far end: never have so many "
           "of the best players been this old.")

    blocks = []
    P = lambda text: blocks.append({"type": "p", "text": text})
    H = lambda text: blocks.append({"type": "h", "text": text})

    if oldest is not None:
        P(f"{oldest['player_name']} made an All-NBA team in {oldest['season']} at "
          f"{oldest['age']:.0f}. That alone would be a curiosity. What makes it a pattern is "
          f"who was with him: over {span}, {now['old_count']} All-NBA selections went to "
          f"players {OLD} or older ({_names(now['old_players'])}).")

    H("Start with the average")
    P(f"The simplest measure says nothing much is happening. All-NBA players over {span} "
      f"averaged {mean_now:.1f} years old. The all-time figure is {all_time_mean:.1f}, and "
      f"every five-season stretch since 1955 falls between {mean_lo:.1f} and {mean_best:.1f}.")
    P(f"{'The latest stretch ties the oldest on record' if abs(mean_now - mean_best) < 0.15 else 'The latest stretch is near the top of that range'}"
      f" ({mean_best_at}: {mean_best:.1f}), but the range is narrow. A year or so of "
      f"drift in the average is noise, not a story.")

    H("The middle and the upper quartile")
    P(f"The median is even calmer: {now['median']:.1f} over {span}, a typical value for any era. "
      f"Half of All-NBA players are still under {now['median']:.0f}.")
    P(f"The upper quartile, the age that a quarter of selections are older than, is "
      f"{q75_now:.1f}. That's high, but {'not a record' if q75_now < q75_best else 'only just a record'}: "
      f"{q75_best_at} reached {q75_best:.1f}"
      + (f", when {_names(q75_vets, 3)} were All-NBA in their 30s." if q75_vets else "."))

    H("Where it shows: the far end")
    P(f"Move further out and the picture changes. The 90th percentile, the age only one "
      f"selection in ten is older than, is {q90_now:.1f} over {span}. The previous high "
      f"was {q90_best:.1f} ({q90_best_at}).")
    P(f"The clearest single number is the share of selections aged {OLD} or older: "
      f"{_pct(old_now)} over {span}. Before that, no five-season stretch was above "
      f"{_pct(old_best)} ({old_best_at}), and {under5} of {len(earlier)} were under 5%.")
    blocks.append({"type": "figure", "title": f"Share of All-NBA selections aged {OLD} or older",
                   "chart": {"type": "bars", "unit": "%", "highlight": len(allnba) - 1,
                             "items": [{"label": r.label, "tick": r.tick, "value": round(r.old_share * 100, 1),
                                        "note": (f"{r.old_count} of {r.n}: {_names(r.old_players, 3)}"
                                                 if r.old_count else f"none of {r.n}")}
                                       for r in allnba.itertuples()]},
                   "caption": f"Five-season windows ending {_season_label(int(now['end']))}. "
                              "All-NBA had 10 places a season until 1988-89, 15 since."})
    blocks.append({"type": "figure", "title": "Age of All-NBA players: the middle vs the far end",
                   "chart": {"type": "lines", "unit": "years old",
                             "x": allnba["tick"].tolist(),
                             "series": [
                                 {"label": "90th percentile", "values": allnba["q90"].round(1).tolist()},
                                 {"label": "Upper quartile", "values": allnba["q75"].round(1).tolist()},
                                 {"label": "Average", "values": allnba["mean"].round(1).tolist()},
                                 {"label": "Median", "values": allnba["median"].round(1).tolist()}]},
                   "caption": "The average and median stay near 28 in every era; the 90th "
                              "percentile breaks away only in the latest window."})

    H("Not one ageless star, several at once")
    if before_players:
        P(f"Old All-NBA players aren't new. Before {_season_label(int(now['start']))}, there were "
          f"{len(before_tail)} selections of players {OLD} or older, spread over "
          f"{before_seasons} seasons and {before_players} players"
          + (f"; {top_old.index[0]} alone had {top_old.iloc[0]} of them." if top_old.iloc[0] > 1 else "."))
    P(f"What's new is having several at the same time. {span} had {now['old_count']} such "
      f"selections from {len(now['old_players'])} different players.")
    if star_now is not None and star_old_best is not None:
        P(f"All-Star rosters, which are bigger and partly fan-voted, show the same thing "
          f"more mildly: {_pct(star_now['old_share'])} of All-Stars over "
          f"{star_now['label']} were {OLD} or older, against a previous high of "
          f"{_pct(star_old_best)}.")

    if not league.empty and len(league) >= 20:
        # same windows as the stars, completed seasons only
        done = league[league["y"] <= int(now["end"])]
        lw = []
        for r in allnba.itertuples():
            seg = done[(done["y"] >= r.start) & (done["y"] <= r.end)]
            if len(seg) == WINDOW:
                lw.append({"label": r.label, "tick": r.tick, "stars": r.old_share,
                           "league": seg["old_share"].mean(), "age": seg["age"].mean(),
                           "young": seg["young_share"].mean()})
        lw = pd.DataFrame(lw)
        H("Is the whole league older?")
        last = lw.iloc[-1]
        oldest_w = lw.loc[lw["age"].idxmax()]
        young_w = lw.iloc[:-1]["young"].max()
        P(f"No, the opposite. Weighted by minutes played, the league over {last['label']} "
          f"averaged {last['age']:.1f} years old. At its oldest ({oldest_w['label']}) it was "
          f"{oldest_w['age']:.1f}.")
        P(f"Players under {YOUNG} got {_pct(last['young'])} of all minutes over {last['label']}"
          + (", more than in any earlier stretch." if last["young"] > young_w
             else f", near the high of {_pct(young_w)}."))
        P(f"And players {OLD} and older got {_pct(last['league'])} of minutes, "
          f"{'less than' if last['league'] < lw['league'].max() - 0.005 else 'about the same as'} "
          f"the {_pct(lw['league'].max())} of {lw.loc[lw['league'].idxmax(), 'label']}.")

        H("The gap is the story")
        gap_before = lw.iloc[:-1]
        P(f"Put the two together. Over {last['label']}, {_pct(last['stars'])} of All-NBA "
          f"selections went to players {OLD}+, while players that age played only "
          f"{_pct(last['league'])} of the league's minutes.")
        gaps = gap_before["stars"] - gap_before["league"]
        close = int((gaps <= 0.025).sum())
        exc = gap_before[gaps > 0.025]
        exc_text = ""
        if len(exc):
            names = []
            for r in exc.itertuples():
                w = allnba[allnba["label"] == r.label].iloc[0]
                names.append(f"{r.label} ({_names(w['old_players'], 2)})")
            exc_text = (f" The exception{'s' if len(exc) > 1 else ''}: " + "; ".join(names) + ".")
        P(f"Historically the two numbers sat close together. In {close} of {len(gap_before)} "
          f"earlier stretches, the All-NBA share was no more than 2 points above the league "
          f"share, and often below it.{exc_text} Now it's {last['stars'] / last['league']:.1f} "
          f"times the league share.")
        P("So it isn't that basketball got older. The league got younger, and a few stars "
          "refused to.")
        blocks.append({"type": "figure", "title": f"Players {OLD}+: share of All-NBA picks vs share of all minutes",
                       "chart": {"type": "lines", "unit": "%",
                                 "x": lw["tick"].tolist(),
                                 "series": [
                                     {"label": "All-NBA selections", "values": (lw["stars"] * 100).round(1).tolist()},
                                     {"label": "League minutes", "values": (lw["league"] * 100).round(1).tolist()}]},
                       "caption": f"Five-season windows. League minutes use every player with a known "
                                  f"birthdate (over 90% of minutes in every season)."})
        blocks.append({"type": "figure", "title": "Average age of the league, weighted by minutes",
                       "chart": {"type": "lines", "unit": "years old",
                                 "x": league["season"].tolist(),
                                 "series": [{"label": "League average",
                                             "values": league["age"].round(2).tolist()}]},
                       "caption": "Each player's age counts in proportion to the minutes he played. "
                                  "The last point is this season so far."})

    H("What to watch")
    P(f"The tail is a handful of players, so it can fade fast. If the stars now in their "
      f"late 30s retire without a new group replacing them, the {OLD}+ share falls back "
      f"toward its old level. If a new group of stars follows them into their mid-30s, "
      f"it's a lasting change in how long the best players stay at the top.")

    method = [
        {"title": "Ages", "text": "Each player's age on February 1 of the season, the usual "
                                  "midseason reference date, from his birthdate."},
        {"title": "Five-season windows", "text": f"Stars are compared in {WINDOW}-season windows "
            "ending at the latest season with selections: 50 All-NBA selections a window before "
            "1988-89, 75 since. Records are checked against every earlier five-season stretch, "
            "not only these windows."},
        {"title": "Counting", "text": "A player picked in several seasons counts once per "
            "season. All-Stars include injury replacements."},
        {"title": "The whole league", "text": "League-wide ages weight each player by his "
            "minutes that season. Birthdates come from NBA.com (via Wyatt Walsh's NBA Database "
            "on Kaggle) and ESPN rosters for recent players, and cover over 90% of minutes in "
            "every season."},
    ]
    return {"title": title, "headline": headline, "dek": dek, "blocks": blocks, "method": method,
            "windows": allnba, "league": league}
