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
THEN = "1960s"
RECENT = 5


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
