"""Why did 20-rebound games fade? A breakdown of the league's top rebounders.

A top rebounder's rebounds per game is the product of three things:

    rebounds per game = minutes / 48 x share of the game's rebounds he grabs
                        while on the floor x rebounds available per game

so the change between two eras is the product of fewer available
rebounds, fewer minutes, and a bigger or smaller share while playing. Height
and how much of his own team's rebounding he takes are shown alongside.

Top rebounders: each season's top 10 in rebounds per game among players in at
least half their team's games. Needs season_totals_all and player_size
(seed.py --careers) and league_seasons (seed.py --history).
"""

import numpy as np
import pandas as pd

TOP_N = 10
# The story starts at the ABA merger: from 1976-77 every top player is in one
# league, and box scores carry the same stats (offensive and defensive
# rebounds from 1973-74, turnovers from 1977-78). The 1960s, with twice the
# rebounds per game, would make any later era look like a collapse.
SINCE = "1976-77"
THEN = "late 1970s"                      # the first post-merger seasons
THEN_SEASONS = ("1976-77", "1979-80")
RECENT = 5


def period(season, since=SINCE):
    """Decade label for a season, "late 1970s" for the partial first one."""
    decade = f"{season[:3]}0s"
    if since and season[:3] == since[:3] and since[3] != "0":
        return f"late {decade}"
    return decade


def seasons_table(totals, league_seasons, sizes):
    t = totals.merge(sizes[["player_id", "height_in"]], on="player_id", how="left")
    rows = []
    for season, g in t.groupby("season"):
        g = g[(g["gp"] > 0) & g["min"].notna()]
        lg = league_seasons[league_seasons["season"] == season]
        if lg.empty or g["reb"].sum() == 0 or g["min"].sum() == 0:
            continue
        team_games, team_reb = float(lg["team_games"].iloc[0]), float(lg["team_reb"].iloc[0])
        if not team_reb or not team_games:
            continue
        q = g[g["gp"] >= 0.5 * g["gp"].max()].assign(rpg=lambda d: d["reb"] / d["gp"],
                                                       mpg=lambda d: d["min"] / d["gp"])
        top = q.nlargest(TOP_N, "rpg")
        if top["min"].sum() == 0:
            continue
        share_on_floor = (top["reb"].sum() / top["min"].sum() * 48) / (2 * team_reb)
        by_team = g[g["team"] != "TOT"].groupby("team")["reb"]
        team_share = (by_team.max() / by_team.sum()).mean()
        heights = g.dropna(subset=["height_in"])
        rows.append({
            "season": season,
            "top_rpg": top["rpg"].mean(),
            "available": 2 * team_reb,                    # rebounds per game, both teams
            "misses": 2 * (g["fga"].sum() - g["fgm"].sum()) / team_games,
            "fg_pct": g["fgm"].sum() / g["fga"].sum() if g["fga"].sum() else None,
            "top_mpg": top["mpg"].mean(),
            "share_on_floor": share_on_floor,
            "team_share": team_share,
            "height_top": top["height_in"].mean(),
            "height_all": (np.average(heights["height_in"], weights=heights["min"])
                           if heights["min"].sum() else None),
        })
    return pd.DataFrame(rows)


def _era(df, which):
    if which == "recent":
        return df.tail(RECENT).mean(numeric_only=True)
    if which == THEN:
        lo, hi = THEN_SEASONS
        return df[(df["season"] >= lo) & (df["season"] <= hi)].mean(numeric_only=True)
    decade = df[df["season"].str[:3] == which[:3]]
    return decade.mean(numeric_only=True)


def breakdown(df, then=THEN):
    """Each factor's own effect on top rebounders' per-game average, then vs now."""
    a, b = _era(df, then), _era(df, "recent")
    effects = {k: b[k] / a[k] - 1 for k in ("available", "top_mpg", "share_on_floor")}
    return a, b, effects


def height_text(inches):
    feet, rest = divmod(inches, 12)
    return f"{int(feet)}-{rest:.1f}"


P36_MIN = 27   # minutes for a per-36 game to count: at 27, a 20-per-36 pace is 15 rebounds,
               # and every 15-rebound game is stored (league_games), so none are missed


def per36_by_decade(conn, current=None, since=SINCE):
    """Per decade (from `since`, the merger), per 1,000 team games: raw
    20-rebound games, and games at a 20-rebounds-per-36-minutes pace in 27+
    minutes, which takes minutes out of it. Periods where minutes are missing
    for some games are scaled up by the share that have them."""
    g = pd.read_sql("SELECT season, reb, min FROM league_games WHERE reb >= 15", conn)
    seasons = pd.read_sql("SELECT season, team_games FROM league_seasons", conn)
    if current:
        g, seasons = g[g["season"] != current], seasons[seasons["season"] != current]
    if since:
        g, seasons = g[g["season"] >= since], seasons[seasons["season"] >= since]
    g["decade"] = g["season"].map(lambda s: period(s, since))
    seasons["decade"] = seasons["season"].map(lambda s: period(s, since))
    games = seasons.groupby("decade")["team_games"].sum()
    rows = []
    for decade, d in sorted(g.groupby("decade"), key=lambda kv: kv[0].split()[-1]):
        if decade not in games.index or decade < "1960s":
            continue       # the 1950s box scores mostly lack minutes
        timed = d[d["min"] > 0]
        coverage = len(timed[timed["reb"] >= 15]) / len(d) if len(d) else 0
        raw = int((d["reb"] >= 20).sum())
        p36 = int(((timed["reb"] * 36 / timed["min"] >= 20) & (timed["min"] >= P36_MIN)).sum())
        p36_scaled = p36 / coverage if coverage else float("nan")
        tg = float(games[decade])
        rows.append({"decade": decade, "raw": raw, "per36": round(p36_scaled),
                     "raw_rate": raw / tg * 1000, "per36_rate": p36_scaled / tg * 1000,
                     "coverage": coverage,
                     "avg_min": float(d.loc[d["reb"] >= 20, "min"][d["min"] > 0].mean())})
    return pd.DataFrame(rows)


def per36_summary(p36):
    """(sentence, numbers) for how much of the drop is minutes, from per36_by_decade."""
    import math
    if p36 is None or len(p36) < 2:
        return "", {}
    first, last = p36.iloc[0], p36.iloc[-1]
    mid = p36[p36["decade"] == "2000s"]
    raw_drop = last["raw_rate"] / first["raw_rate"] - 1
    p36_drop = last["per36_rate"] / first["per36_rate"] - 1
    share = 1 - math.log(last["per36_rate"] / first["per36_rate"]) / math.log(last["raw_rate"] / first["raw_rate"])
    text = (f"Count each game at its pace per 36 minutes instead (20 or more per 36, in {P36_MIN}+ minutes), "
            f"and the drop since the {first['decade']} goes from {abs(raw_drop):.0%} to {abs(p36_drop):.0%}: "
            f"fewer minutes account for about {share:.0%} of it.")
    if len(mid):
        m = mid.iloc[0]
        text += (f" Since the 2000s it reverses: games at a 20-per-36 pace rose from {m['per36_rate']:.1f} to "
                 f"{last['per36_rate']:.1f} per 1,000 team games while raw 20-rebound games went from "
                 f"{m['raw_rate']:.1f} to {last['raw_rate']:.1f}. Today's big men still rebound at that rate; "
                 f"they play about {m['avg_min'] - last['avg_min']:.0f} fewer minutes in those games "
                 f"({m['avg_min']:.0f} then, {last['avg_min']:.0f} now).")
    return text, {"share": share}
