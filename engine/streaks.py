"""Streaks, and how unusual they are.

The chance of a streak is computed exactly, not simulated: for a team (or a
player's teams) that wins each game with probability p, the chance of at
least one run of k wins (or k losses) somewhere in n games comes from a small
dynamic program over the length of the current run.

Used by team form answers ("are the Hornets winning lately?": the last ten,
the current streak, the season's longest runs and how often a team that good
has one that long) and by the Jordan story (his teams going years without
losing three in a row, and how improbable that was).
"""

import pandas as pd

from engine.vocab import CURRENT_SEASON


def p_run(n, p, k):
    """Chance of at least one run of k or more successes in n independent
    games, each a success with probability p."""
    if k <= 0:
        return 1.0
    if n < k or p <= 0:
        return 0.0
    if p >= 1:
        return 1.0
    # state: length of the current run (0..k-1); absorbed once it reaches k
    probs = [1.0] + [0.0] * (k - 1)
    hit = 0.0
    for _ in range(n):
        new = [0.0] * k
        for r, pr in enumerate(probs):
            if not pr:
                continue
            new[0] += pr * (1 - p)
            if r + 1 >= k:
                hit += pr * p
            else:
                new[r + 1] += pr * p
        probs = new
    return hit


def runs(results, win="W"):
    """[(kind, length, start index, end index)] for each run in a W/L list."""
    out = []
    i = 0
    while i < len(results):
        j = i
        while j + 1 < len(results) and results[j + 1] == results[i]:
            j += 1
        out.append((results[i], j - i + 1, i, j))
        i = j + 1
    return out


def longest_without(results, k=3, loss="L"):
    """The longest stretch of games with no k straight losses:
    (games, start index, end index)."""
    best = (0, 0, -1)
    start, streak = 0, 0
    for i, r in enumerate(results):
        streak = streak + 1 if r == loss else 0
        if streak >= k:
            start = i - (k - 2)           # the stretch restarts after the first of these losses
            streak = k - 1
        if i - start + 1 > best[0]:
            best = (i - start + 1, start, i)
    return best


def team_form(conn, team, season=CURRENT_SEASON):
    """The team's recent form and its streaks this season, each with how often
    a team that good has a run that long in a full season."""
    tg = pd.read_sql("SELECT game_date, matchup, wl, plus_minus FROM team_games WHERE season = ? AND team = ?",
                     conn, params=[season, team])
    tg = tg[tg["wl"].isin(["W", "L"])]
    if tg.empty:
        return None
    tg["date"] = pd.to_datetime(tg["game_date"], format="mixed")
    tg = tg.sort_values("date").reset_index(drop=True)
    wl = list(tg["wl"])
    w, l = wl.count("W"), wl.count("L")
    p = w / len(wl)
    season_games = 82
    rs = runs(wl)
    cur = rs[-1]
    longest_w = max((r for r in rs if r[0] == "W"), key=lambda r: r[1], default=None)
    longest_l = max((r for r in rs if r[0] == "L"), key=lambda r: r[1], default=None)

    def chance(kind, k):
        # how often a team with this win rate has a run of k at some point in a season
        return p_run(season_games, p if kind == "W" else 1 - p, k)

    def span(r):
        return (tg.loc[r[2], "date"], tg.loc[r[3], "date"])

    last10 = tg.tail(10)
    return {"w": w, "l": l, "p": p, "games": len(wl),
            "last10": (int((last10["wl"] == "W").sum()), int((last10["wl"] == "L").sum())),
            "last10_margin": float(last10["plus_minus"].mean()), "margin": float(tg["plus_minus"].mean()),
            "current": {"kind": cur[0], "length": cur[1], "chance": chance(cur[0], cur[1]),
                        "since": tg.loc[cur[2], "date"]},
            "longest_w": None if not longest_w else {"length": longest_w[1], "chance": chance("W", longest_w[1]),
                                                     "span": span(longest_w)},
            "longest_l": None if not longest_l else {"length": longest_l[1], "chance": chance("L", longest_l[1]),
                                                     "span": span(longest_l)},
            "results": wl}


def no_three_run(games, k=3):
    """The longest stretch of a player's games with no k straight losses
    inside a season (a skid that crosses a season, an injury or a retirement
    doesn't count: it isn't a run of games in a row), and the chance of it:
    for each season in the stretch, the chance that a team winning that
    season's share of games plays that many without k straight losses,
    multiplied together. games: DataFrame of date, season, wl in order."""
    wl, season = list(games["wl"]), list(games["season"])
    best = (0, 0, -1)
    start, streak = 0, 0
    for i in range(len(wl)):
        if i and season[i] != season[i - 1]:
            streak = 0
        streak = streak + 1 if wl[i] == "L" else 0
        if streak >= k:
            start = i - (k - 2)
            streak = k - 1
        if i - start + 1 > best[0]:
            best = (i - start + 1, start, i)
    n, a, b = best
    seg = games.iloc[a:b + 1]
    chance = 1.0
    for _, sg in seg.groupby("season", sort=False):
        p = (sg["wl"] == "W").mean()
        chance *= 1 - p_run(len(sg), 1 - p, k)
    return {"games": n, "start": seg["date"].iloc[0], "end": seg["date"].iloc[-1],
            "win_pct": float((seg["wl"] == "W").mean()), "chance": chance,
            "seasons": seg["season"].nunique()}
