"""Playoff campaigns with advanced stats, computed from the playoff box scores
(engine/playoffs.py).

Basketball-Reference's numbers come from the Kaggle download for the regular
season only (engine/advanced.py), so playoff advanced stats are computed here:

- PER, John Hollinger's player efficiency rating, from his published formula:
  credit for made shots, assists, rebounds, steals and blocks, debits for
  misses, turnovers and fouls, each valued by that year's league (here, that
  year's playoffs), adjusted for team pace and scaled so the playoff average
  is 15. Values land close to Basketball-Reference's playoff PER, not on it.
- TS%, true shooting: points / (2 x (FGA + 0.44 x FTA)).
- Game Score (Hollinger), averaged per game.

Turnovers were first recorded in 1977-78 (steals and blocks in 1973-74), so PER
is only computed from 1977-78 on.

A campaign is one player's playoffs in one season. "Deep runs" are teams that
reached the last four (conference finals or later): the four teams whose last
playoff game came latest.
"""

import pandas as pd

FIRST_PER_SEASON = "1977-78"
STATS = ["min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb",
         "ast", "stl", "blk", "tov", "pf", "pts"]


def _label(season_id):
    y = int(str(season_id)[1:])
    return f"{y}-{str(y + 1)[-2:]}"


def load_games(conn):
    try:
        df = pd.read_sql("SELECT * FROM playoff_games", conn)
    except pd.errors.DatabaseError:
        return pd.DataFrame()
    if df.empty:
        return df
    df["season"] = df["season_id"].map(_label)
    df["team"] = df["matchup"].str[:3]
    df["opp"] = df["matchup"].str[-3:]
    for c in STATS:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    return df


def deep_runs(games):
    """{season: set of teams in the last four}: the four teams whose final
    playoff game came latest (finalists and conference-finals losers)."""
    last = games.groupby(["season", "team"])["game_date"].max().reset_index()
    out = {}
    for season, g in last.groupby("season"):
        out[season] = set(g.sort_values("game_date", ascending=False)["team"].head(4))
    return out


def campaigns(games):
    """One row per player-season of playoffs: totals, per-game lines, TS%,
    Game Score and PER (from 1977-78), plus the team and how far it went."""
    if games.empty:
        return pd.DataFrame()
    g = games
    # game score per game, then averaged
    g = g.assign(game_score=g["pts"] + 0.4 * g["fgm"] - 0.7 * g["fga"] - 0.4 * (g["fta"] - g["ftm"])
                 + 0.7 * g["oreb"] + 0.3 * g["dreb"] + g["stl"] + 0.7 * g["ast"] + 0.7 * g["blk"]
                 - 0.4 * g["pf"] - g["tov"])
    players = (g.groupby(["season", "player_id", "player_name"])
                .agg(**{s: (s, "sum") for s in STATS}, gp=("game_id", "nunique"),
                     game_score=("game_score", "mean"),
                     team=("team", lambda t: t.iloc[-1]))
                .reset_index())
    team = g.groupby(["season", "team"])[STATS].sum()
    opp = g.groupby(["season", "opp"])[STATS].sum()
    opp.index = opp.index.set_names(["season", "team"])
    league = g.groupby("season")[STATS].sum()

    def poss(t, o):
        return 0.5 * ((t["fga"] + 0.4 * t["fta"] - 1.07 * (t["oreb"] / (t["oreb"] + o["dreb"]))
                       * (t["fga"] - t["fgm"]) + t["tov"])
                      + (o["fga"] + 0.4 * o["fta"] - 1.07 * (o["oreb"] / (o["oreb"] + t["dreb"]))
                         * (o["fga"] - o["fgm"]) + o["tov"]))

    team_poss = poss(team, opp.reindex(team.index))
    team_pace = 48 * team_poss / (team["min"] / 5)
    lg_pace = (team_poss.groupby("season").sum()
               / (team["min"].groupby("season").sum() / 5) * 48)

    rows = []
    for r in players.itertuples(index=False):
        rows.append(r._asdict())
    df = pd.DataFrame(rows)

    def per_row(r):
        if r["season"] < FIRST_PER_SEASON or r["min"] <= 0:
            return float("nan")
        lg = league.loc[r["season"]]
        tm = team.loc[(r["season"], r["team"])]
        factor = (2 / 3) - (0.5 * (lg["ast"] / lg["fgm"])) / (2 * (lg["fgm"] / lg["ftm"]))
        vop = lg["pts"] / (lg["fga"] - lg["oreb"] + lg["tov"] + 0.44 * lg["fta"])
        drbp = (lg["reb"] - lg["oreb"]) / lg["reb"]
        tm_ast_fg = tm["ast"] / tm["fgm"]
        u = (1 / r["min"]) * (
            r["fg3m"]
            + (2 / 3) * r["ast"]
            + (2 - factor * tm_ast_fg) * r["fgm"]
            + r["ftm"] * 0.5 * (1 + (1 - tm_ast_fg) + (2 / 3) * tm_ast_fg)
            - vop * r["tov"]
            - vop * drbp * (r["fga"] - r["fgm"])
            - vop * 0.44 * (0.44 + 0.56 * drbp) * (r["fta"] - r["ftm"])
            + vop * (1 - drbp) * (r["reb"] - r["oreb"])
            + vop * drbp * r["oreb"]
            + vop * r["stl"]
            + vop * drbp * r["blk"]
            - r["pf"] * ((lg["ftm"] / lg["pf"]) - 0.44 * (lg["fta"] / lg["pf"]) * vop))
        pace = team_pace.loc[(r["season"], r["team"])]
        return u * (lg_pace.loc[r["season"]] / pace)

    df["aper"] = df.apply(per_row, axis=1)
    # scale so the minutes-weighted playoff average is 15 each season
    weighted = (df["aper"] * df["min"]).groupby(df["season"]).sum() / \
        df["min"].where(df["aper"].notna()).groupby(df["season"]).sum()
    df["per"] = df["aper"] * 15 / df["season"].map(weighted)
    df["ts_pct"] = df["pts"] / (2 * (df["fga"] + 0.44 * df["fta"])).where(df["fga"] + df["fta"] > 0)
    for s in ("pts", "reb", "ast", "min"):
        df[f"{s}_pg"] = df[s] / df["gp"]
    runs = deep_runs(games)
    last = games.groupby(["season", "team"])["game_date"].max().reset_index()
    finals = {season: set(grp.sort_values("game_date", ascending=False)["team"].head(2))
              for season, grp in last.groupby("season")}
    df["deep_run"] = [r.team in runs.get(r.season, set()) for r in df.itertuples()]
    df["finals"] = [r.team in finals.get(r.season, set()) for r in df.itertuples()]
    return df.drop(columns=["aper"])


def best(df, by="per", min_games=8, min_mpg=25, deep=True, limit=10):
    """Top campaigns by a stat among qualified ones."""
    q = df[(df["gp"] >= min_games) & (df["min_pg"] >= min_mpg)]
    if deep:
        q = q[q["deep_run"]]
    q = q[q[by].notna()]
    return q.sort_values(by, ascending=False).head(limit)


def ensure(conn):
    """The playoff_campaigns table, rebuilt only when the playoff games changed
    (computing takes several seconds; answering from the table is instant)."""
    n = conn.execute("SELECT COUNT(*) FROM playoff_games").fetchone()[0] \
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'playoff_games'").fetchone() else 0
    if not n:
        return pd.DataFrame()
    from engine.fetch import _last_refresh
    if _last_refresh(conn, "playoff_campaigns") == str(n):
        try:
            df = pd.read_sql("SELECT * FROM playoff_campaigns", conn)
            return df.astype({"deep_run": bool, "finals": bool})
        except pd.errors.DatabaseError:
            pass
    df = campaigns(load_games(conn))
    df.to_sql("playoff_campaigns", conn, if_exists="replace", index=False)
    conn.execute("INSERT OR REPLACE INTO refresh_log VALUES (?, ?)", ("playoff_campaigns", str(n)))
    conn.commit()
    return df
