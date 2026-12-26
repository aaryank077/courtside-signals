"""Best three-year primes: every star's seasons broken into the pieces a
points formula can weigh, so the web app can rank three-season stretches with
anyone's weights.

One row per player-season (NBA and BAA, complete seasons only), for players
with at least one All-NBA pick, a top-five MVP finish, a Defensive Player of
the Year award or three All-Star games. Each row carries:

- team: won the title, Finals MVP
- honors: MVP finish (1st, 2nd or 3rd), Defensive Player of the Year, All-NBA team (1st/2nd/3rd),
  All-Defensive team (1st/2nd), All-Star, scoring title
- numbers: points, rebounds, assists, steals and blocks a game, PER, Win
  Shares and Box Plus/Minus, each also as standard deviations above that
  season's average qualified player (z), which is what the formula uses, so a
  1962 rebound and a 2022 rebound count for what they were worth then
- records: his team's regular-season wins and losses, his playoff wins and losses

Eras: z-scores already measure each season against its own league; the web
app can also limit the ranking to an era. Some pieces didn't exist early on
(steals, blocks and BPM from 1973-74, All-Defensive from 1968-69, Finals MVP
from 1969, MVP from 1955-56, Defensive Player of the Year from 1982-83), so older primes score lower on those.

Sources: Basketball-Reference's season files (the Kaggle bballref.zip, loaded
with seed.py --advanced: per game, advanced, award voting, end-of-season
teams, All-Star selections, team summaries) and what's stored from NBA.com
(champions, Finals MVPs, playoff game logs).
"""

import zipfile

import numpy as np
import pandas as pd

from engine.advanced import _csv, key
from engine.vocab import CURRENT_SEASON

COMBINED = r"^(TOT|\dTM)$"
Z_STATS = {"pts": "pts_per_game", "reb": "trb_per_game", "ast": "ast_per_game",
           "stl": "stl_per_game", "blk": "blk_per_game"}
ADV = ["per", "ws", "bpm"]
ERAS = [("All eras", None, None), ("Before the merger", "1946-47", "1975-76"),
        ("1977 to 1998", "1976-77", "1997-98"), ("1999 to 2014", "1998-99", "2013-14"),
        ("2015 on", "2014-15", None)]


def _label(end_year):
    y = int(end_year)
    return f"{y - 1}-{str(y)[-2:]}"


def _z(df, col, qualified):
    """Standard deviations above the season's average qualified player."""
    out = pd.Series(np.nan, index=df.index)
    for season, g in df[qualified].groupby("season"):
        v = g[col].astype(float)
        sd = v.std()
        if sd and sd == sd:
            idx = df.index[(df["season"] == season)]
            out[idx] = (df.loc[idx, col].astype(float) - v.mean()) / sd
    return out


def build(conn, path):
    """Read the zip, combine it with what's stored, write prime_seasons."""
    with zipfile.ZipFile(path) as z:
        pg = _csv(z, r"Player Per Game\.csv$")
        shares = _csv(z, r"Player Award Shares\.csv$")
        teams = _csv(z, r"End of Season Teams\.csv$")
        stars = _csv(z, r"All-Star Selections\.csv$")
        summ = _csv(z, r"Team Summaries\.csv$")
        adv = _csv(z, r"(^|/)Advanced\.csv$")
    if pg is None or teams is None or summ is None:
        raise ValueError("The zip is missing Player Per Game, End of Season Teams or Team Summaries.")
    last_done = int(CURRENT_SEASON[:4])            # 2026-27 -> 2026 (= the 2025-26 season)
    pg = pg[pg["lg"].isin(["NBA", "BAA"]) & (pg["season"] <= last_done)].copy()

    # one row per player-season (a traded player's combined row), plus the
    # team he played the most games for, for his team's record
    combined = pg["team"].astype(str).str.match(COMBINED)
    multi = pg.duplicated(["season", "player_id"], keep=False)
    rows = pg[~multi | combined].copy()
    main_team = (pg[~combined].sort_values("g", ascending=False)
                 .drop_duplicates(["season", "player_id"]).set_index(["season", "player_id"])["team"])
    rows["main_team"] = [main_team.get((s, p), t) for s, p, t in zip(rows["season"], rows["player_id"], rows["team"])]

    # who counts toward the season average: half the games and 20 minutes a night
    longest = rows.groupby("season")["g"].transform("max")
    q = (rows["g"] >= 0.5 * longest) & (rows["mp_per_game"].isna() | (rows["mp_per_game"] >= 20))
    for ours, theirs in Z_STATS.items():
        rows[ours] = pd.to_numeric(rows[theirs], errors="coerce")
        rows[f"z_{ours}"] = _z(rows, ours, q)
    # scoring title: the most points a game among those who played 70% of the games
    able = rows[rows["g"] >= 0.7 * longest]
    leaders = able.loc[able.groupby("season")["pts"].idxmax(), ["season", "player_id"]]
    rows["scoring_title"] = rows.set_index(["season", "player_id"]).index.isin(
        list(leaders.itertuples(index=False, name=None))).astype(int)

    if adv is not None:
        a = adv[adv["lg"].isin(["NBA", "BAA"])].copy()
        ac = a["team"].astype(str).str.match(COMBINED)
        am = a.duplicated(["season", "player_id"], keep=False)
        a = a[~am | ac][["season", "player_id", *ADV]]
        rows = rows.merge(a, on=["season", "player_id"], how="left")
        longest = rows.groupby("season")["g"].transform("max")
        q = (rows["g"] >= 0.5 * longest) & (rows["mp_per_game"].isna() | (rows["mp_per_game"] >= 20))
        for s in ADV:
            rows[s] = pd.to_numeric(rows[s], errors="coerce")
            rows[f"z_{s}"] = _z(rows, s, q)

    # MVP finish (top three by voting points)
    rows["mvp_rank"] = np.nan
    if shares is not None:
        mvp = shares[shares["award"].astype(str).str.lower() == "nba mvp"].copy()
        mvp["rank"] = mvp.groupby("season")["pts_won"].rank(ascending=False, method="min")
        mvp5 = mvp[mvp["rank"] <= 5].set_index(["season", "player_id"])["rank"]
        rows["mvp_rank"] = [mvp5.get((s, p), np.nan) for s, p in zip(rows["season"], rows["player_id"])]
    # Defensive Player of the Year (from 1982-83)
    rows["dpoy"] = 0
    if shares is not None:
        d = shares[(shares["award"].astype(str).str.lower() == "nba dpoy") & shares["winner"].astype(bool)]
        won = set(zip(d["season"], d["player_id"]))
        rows["dpoy"] = [int((s, p) in won) for s, p in zip(rows["season"], rows["player_id"])]

    # All-NBA and All-Defensive team, All-Star
    teams = teams[teams["lg"].isin(["NBA", "BAA"])]
    num = {"1st": 1, "2nd": 2, "3rd": 3}
    for kind, col in (("All-NBA", "all_nba"), ("All-BAA", "all_nba"), ("All-Defense", "all_def")):
        t = teams[teams["type"] == kind]
        m = dict(zip(zip(t["season"], t["player_id"]), t["number_tm"].map(num)))
        vals = [m.get((s, p)) for s, p in zip(rows["season"], rows["player_id"])]
        rows[col] = rows[col].fillna(pd.Series(vals, index=rows.index)) if col in rows else vals
    rows["all_star"] = 0
    if stars is not None:
        st = set(zip(stars[stars["lg"] == "NBA"]["season"], stars[stars["lg"] == "NBA"]["player_id"]))
        rows["all_star"] = [int((s, p) in st) for s, p in zip(rows["season"], rows["player_id"])]

    # his team's regular-season record (the team he played most for)
    summ = summ[summ["lg"].isin(["NBA", "BAA"])]
    rec = summ.set_index(["season", "abbreviation"])[["w", "l"]]
    wl = [rec.loc[(s, t)] if (s, t) in rec.index else None for s, t in zip(rows["season"], rows["main_team"])]
    ok = lambda r, c: r is not None and r[c] == r[c]
    rows["team_w"] = [int(r["w"]) if ok(r, "w") else None for r in wl]
    rows["team_l"] = [int(r["l"]) if ok(r, "l") else None for r in wl]

    rows["season_label"] = rows["season"].map(_label)
    rows["key"] = rows["player"].map(key)

    # from NBA.com: titles, Finals MVPs, playoff record, NBA ids for headshots
    by_key = {(k, s): i for k, s, i in zip(rows["key"], rows["season_label"], rows.index)}
    rows["title"] = 0
    rows["finals_mvp"] = 0
    rows["po_w"] = 0
    rows["po_l"] = 0
    rows["nba_id"] = None
    try:
        po = pd.read_sql("SELECT player_id, player_name, season_id, matchup, wl FROM playoff_games", conn)
        champs = pd.read_sql("SELECT season, team FROM champions", conn)
        champ = dict(zip(champs["season"], champs["team"]))
        po["season"] = po["season_id"].astype(str).str[1:].astype(int).map(lambda y: f"{y}-{str(y + 1)[-2:]}")
        po["k"] = po["player_name"].map(key)
        for (k, s, pid), g in po.groupby(["k", "season", "player_id"]):
            i = by_key.get((k, s))
            if i is None:
                continue
            rows.at[i, "po_w"] = int((g["wl"] == "W").sum())
            rows.at[i, "po_l"] = int((g["wl"] == "L").sum())
            rows.at[i, "title"] = int(champ.get(s) is not None and (g["matchup"].str[:3] == champ.get(s)).any())
            rows.at[i, "nba_id"] = int(pid)
    except Exception:
        pass
    # seasons the voting file doesn't have yet (it lags a season): MVP and DPOY
    # winners from NBA.com's award list (only the winner, so no 2nd or 3rd)
    try:
        aw = pd.read_sql("SELECT player_name, season, award FROM player_awards WHERE award IN ('mvp', 'dpoy')", conn)
        have = {"mvp": set(rows.loc[rows["mvp_rank"] == 1, "season_label"]),
                "dpoy": set(rows.loc[rows["dpoy"] == 1, "season_label"])}
        for r in aw.itertuples():
            if r.season in have[r.award]:
                continue
            i = by_key.get((key(r.player_name), r.season))
            if i is not None:
                if r.award == "mvp":
                    rows.at[i, "mvp_rank"] = 1
                else:
                    rows.at[i, "dpoy"] = 1
    except Exception:
        pass
    try:
        fm = pd.read_sql("SELECT player_name, season FROM player_awards WHERE award = 'finals_mvp'", conn)
        for r in fm.itertuples():
            i = by_key.get((key(r.player_name), r.season))
            if i is not None:
                rows.at[i, "finals_mvp"] = 1
    except Exception:
        pass
    try:
        ids = pd.read_sql("SELECT DISTINCT player_id, player_name, season FROM season_totals_all", conn)
        for r in ids.itertuples():
            i = by_key.get((key(r.player_name), r.season))
            if i is not None and rows.at[i, "nba_id"] is None:
                rows.at[i, "nba_id"] = int(r.player_id)
    except Exception:
        pass

    # stars only: an All-NBA pick, a top-five MVP finish or three All-Star games
    g = rows.groupby("player_id")
    keep = (g["all_nba"].transform(lambda x: x.notna().any())
            | g["mvp_rank"].transform(lambda x: x.notna().any())
            | (g["dpoy"].transform("sum") >= 1)
            | (g["all_star"].transform("sum") >= 3))
    out = rows[keep][["player_id", "player", "nba_id", "season_label", "age", "main_team", "g",
                      *Z_STATS, *[f"z_{s}" for s in Z_STATS], *[c for c in ADV if c in rows],
                      *[f"z_{s}" for s in ADV if f"z_{s}" in rows], "mvp_rank", "dpoy", "all_nba", "all_def",
                      "all_star", "scoring_title", "title", "finals_mvp", "team_w", "team_l", "po_w", "po_l"]]
    out = out.rename(columns={"player_id": "bref_id", "season_label": "season", "main_team": "team"})
    out.to_sql("prime_seasons", conn, if_exists="replace", index=False)
    conn.commit()
    return len(out), out["bref_id"].nunique()


SENT = ["season", "age", "team", "pts", "reb", "ast", "z_pts", "z_reb", "z_ast", "z_stl", "z_blk", "z_per", "z_ws", "z_bpm", "mvp_rank", "dpoy", "all_nba",
        "all_def", "all_star", "scoring_title", "title", "finals_mvp", "team_w", "team_l", "po_w", "po_l"]


def payload(conn):
    """prime_seasons for the web app, compact: only the columns it uses, each as
    one list, players in order with how many seasons are theirs. A below-average
    stat scores nothing, so it's sent as 0."""
    try:
        df = pd.read_sql("SELECT * FROM prime_seasons ORDER BY bref_id, season", conn)
    except Exception:
        return None
    if df.empty:
        return None
    players = []
    for b, g in df.groupby("bref_id"):          # in the same order as the rows
        ids = g["nba_id"].dropna()
        players.append([b, g["player"].iloc[0], int(ids.iloc[0]) if len(ids) else None, len(g)])
    columns = {}
    for c in SENT:
        v = df[c]
        if v.dtype == float:
            v = v.clip(lower=0).round(2) if c.startswith("z_") else v.round(1)
        v = v.astype(object).where(df[c].notna(), None)
        # whole numbers as ints: shorter JSON
        columns[c] = [int(x) if isinstance(x, float) and x.is_integer() else x for x in v.tolist()]
    return {"columns": columns, "players": players, "eras": [{"label": l, "from": a, "to": b} for l, a, b in ERAS]}
