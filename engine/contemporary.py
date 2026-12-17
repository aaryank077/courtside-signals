"""This season, for the Projections tab: record chases and young players'
trajectories. No game odds, no projected standings.

Record chases: for each single-season record (points, rebounds, assists,
blocks and steals per game; threes and triple-doubles in a season), this
season's leader, how close he is, and what it would take: the average he'd
need over the games he's likely to play (his team's games left times how
often he's played so far).

Trajectories: this season's best young players (22 and under, or rookies)
against everyone who ever played at the same age over the same number of
seasons: the three closest by points, rebounds, assists and minutes a game,
and how their careers went (career averages, All-Star and All-NBA picks,
titles).

Sources, all stored: season_totals_all (official season totals, 1951-52 on),
games (triple-doubles), team_games (games left), player_bio (birthdates),
player_awards and champions.
"""

import math

import numpy as np
import pandas as pd

from engine.vocab import CURRENT_SEASON

PER_GAME = {"pts": "points", "reb": "rebounds", "ast": "assists", "blk": "blocks", "stl": "steals"}
QUALIFY = 0.7          # a record season: 70% of the most games anyone played that season
SEASON_GAMES = 82


def _seasons(conn):
    df = pd.read_sql("SELECT * FROM season_totals_all", conn)
    df = df[df["gp"] > 0].copy()
    # a traded player's rows: keep the biggest (the combined one)
    df = df.sort_values("gp").groupby(["season", "player_id"], as_index=False).last()
    return df


def _team_games_left(conn, season=CURRENT_SEASON):
    tg = pd.read_sql("SELECT team, COUNT(*) AS gp FROM team_games WHERE season = ? GROUP BY team",
                     conn, params=[season])
    return {r.team: max(0, SEASON_GAMES - int(r.gp)) for r in tg.itertuples()}, \
        {r.team: int(r.gp) for r in tg.itertuples()}


def _triple_doubles(conn):
    g = pd.read_sql("SELECT player_id, player_name, season_id, matchup FROM games "
                    "WHERE pts >= 10 AND reb >= 10 AND ast >= 10", conn)
    g["season"] = g["season_id"].map(lambda s: f"{int(str(s)[1:])}-{str(int(str(s)[1:]) + 1)[-2:]}")
    return g.groupby(["season", "player_id", "player_name"]).agg(
        n=("matchup", "size"), team=("matchup", lambda m: m.iloc[-1][:3])).reset_index()


def chases(conn):
    """[{stat, label, record: {...}, leader: {...}, closeness, need, text}] sorted by closeness."""
    df = _seasons(conn)
    past = df[df["season"] != CURRENT_SEASON]
    now = df[df["season"] == CURRENT_SEASON]
    left, played = _team_games_left(conn)
    out = []
    if now.empty:
        return out
    longest = past.groupby("season")["gp"].transform("max")
    qualified = past[past["gp"] >= QUALIFY * longest]
    now_min = math.ceil(now["gp"].max() * 0.5)
    for stat, word in PER_GAME.items():
        q = qualified[qualified[stat].notna() & (qualified[stat] > 0)]
        if q.empty:
            continue
        rate = q[stat] / q["gp"]
        rec = q.loc[rate.idxmax()]
        record = float(rate.max())
        cur = now[now["gp"] >= now_min]
        crate = cur[stat] / cur["gp"]
        lead = cur.loc[crate.idxmax()]
        avg = float(crate.max())
        team = lead["team"]
        remaining = left.get(team, 0) * (lead["gp"] / max(1, played.get(team, lead["gp"])))
        need = (record * (lead["gp"] + remaining) - lead[stat]) / remaining if remaining >= 1 else None
        out.append({"stat": stat, "label": f"{word.capitalize()} per game",
                    "record": {"value": round(record, 2), "player": rec["player_name"], "season": rec["season"]},
                    "leader": {"value": round(avg, 2), "player": lead["player_name"], "id": int(lead["player_id"]),
                               "team": team, "gp": int(lead["gp"])},
                    "closeness": round(avg / record, 3),
                    "need": None if need is None else round(float(need), 2),
                    "games_left": round(float(remaining))})
    # season totals: threes and triple-doubles
    totals = []
    p3 = past[past["fg3m"].notna()]
    if len(p3):
        rec = p3.loc[p3["fg3m"].idxmax()]
        lead = now.loc[now["fg3m"].idxmax()]
        totals.append(("fg3m", "Threes in a season", float(rec["fg3m"]), rec["player_name"], rec["season"],
                       float(lead["fg3m"]), lead))
    td = _triple_doubles(conn)
    if len(td):
        tpast, tnow = td[td["season"] != CURRENT_SEASON], td[td["season"] == CURRENT_SEASON]
        if len(tpast) and len(tnow):
            rec = tpast.loc[tpast["n"].idxmax()]
            l = tnow.loc[tnow["n"].idxmax()]
            lead = now[now["player_id"] == l["player_id"]]
            lead = lead.iloc[0] if len(lead) else pd.Series({"player_name": l["player_name"], "player_id": l["player_id"],
                                                               "team": l["team"], "gp": 1})
            totals.append(("td", "Triple-doubles in a season", float(rec["n"]), rec["player_name"], rec["season"],
                           float(l["n"]), lead))
    for stat, label, record, holder, season, total, lead in totals:
        team = lead["team"]
        remaining = left.get(team, 0) * (lead["gp"] / max(1, played.get(team, lead["gp"])))
        need = (record + 1 - total) / remaining if remaining >= 1 else None
        out.append({"stat": stat, "label": label,
                    "record": {"value": int(record), "player": holder, "season": season},
                    "leader": {"value": int(total), "player": lead["player_name"], "id": int(lead["player_id"]),
                               "team": team, "gp": int(lead["gp"])},
                    "closeness": round(total / record, 3), "total": True,
                    "need": None if need is None else round(float(need), 2),
                    "games_left": round(float(remaining))})
    for c in out:
        c["text"] = _chase_text(c)
    return sorted(out, key=lambda c: -c["closeness"])


def _chase_text(c):
    r, l = c["record"], c["leader"]
    last = l["player"].split()[-1]
    if c.get("total"):
        unit = "threes" if c["stat"] == "fg3m" else "triple-doubles"
        text = (f"{l['player']} has {l['value']} {unit}; the record is {r['value']} ({r['player']}, {r['season']}).")
        if c["need"] is not None:
            text += (f" To pass it he'd need {c['need']:.1f} a game over the roughly {c['games_left']} "
                     f"games he's likely to play.")
        return text
    text = (f"{l['player']} is averaging {l['value']:.1f}; the record is {r['value']:.1f} "
            f"({r['player']}, {r['season']}).")
    if c["need"] is not None:
        if c["need"] <= l["value"]:
            text += f" Keeping this up would break it."
        else:
            text += (f" {last} would need {c['need']:.1f} a game over the roughly {c['games_left']} games "
                     f"he's likely to play")
            text += "; out of reach." if c["need"] > 1.6 * max(l["value"], 0.1) else "."
    return text


# ---------------------------------------------------------------- trajectories

FEATURES = ["pts", "reb", "ast", "min"]


def _ages(conn, df):
    bio = pd.read_sql("SELECT player_id, birthdate FROM player_bio", conn)
    born = dict(zip(bio["player_id"], pd.to_datetime(bio["birthdate"], errors="coerce")))
    feb1 = df["season"].map(lambda s: pd.Timestamp(int(s[:4]) + 1, 2, 1))
    df = df.assign(born=df["player_id"].map(born))
    return ((feb1 - df["born"]).dt.days / 365.25)


def trajectories(conn, limit=6):
    """[{player, id, age, seasons, line, comps: [{player, age, line, career, honors}]}]"""
    from engine import champions
    df = _seasons(conn)
    df["age"] = _ages(conn, df)
    df = df.sort_values(["player_id", "season"])
    df["n"] = df.groupby("player_id").cumcount() + 1
    # first-n-seasons per-game lines, cumulative
    for f in FEATURES + ["gp"]:
        df[f"c_{f}"] = df.groupby("player_id")[f].cumsum()
    for f in FEATURES:
        df[f"pg_{f}"] = df[f"c_{f}"] / df["c_gp"]
    last_season = df.groupby("player_id")["season"].transform("max")
    now = df[(df["season"] == CURRENT_SEASON) & (df["gp"] >= 10) & df["age"].notna()]
    young = now[(now["age"] <= 22.5) & ((now["pts"] / now["gp"] >= 15) | ((now["n"] == 1) & (now["pts"] / now["gp"] >= 12)))]
    young = young.assign(ppg=young["pts"] / young["gp"]).sort_values("ppg", ascending=False).head(limit)
    # comparables: finished (or long) careers, same season count, age within a year
    pool = df[(last_season < CURRENT_SEASON) | (df["n"] + 4 <= df.groupby("player_id")["n"].transform("max"))]
    pool = pool[pool["season"] < CURRENT_SEASON]
    awards = pd.read_sql("SELECT player_id, award FROM player_awards", conn)
    career = pd.read_sql("SELECT player_id, player_name, gp, pts, reb, ast FROM career_totals", conn).set_index("player_id")
    out = []
    for p in young.itertuples():
        cands = pool[(pool["n"] == p.n) & (pool["age"].sub(p.age).abs() <= 1.0) & (pool["c_gp"] >= 0.5 * p.c_gp)]
        cands = cands[cands["player_id"] != p.player_id]
        if cands.empty:
            continue
        X = cands[[f"pg_{f}" for f in FEATURES]].to_numpy(dtype=float)
        x = np.array([getattr(p, f"pg_{f}") for f in FEATURES], dtype=float)
        sd = X.std(axis=0)
        sd[sd == 0] = 1
        dist = np.sqrt((((X - x) / sd) ** 2).sum(axis=1))
        cands = cands.assign(dist=dist).sort_values("dist").head(3)
        comps = []
        for c in cands.itertuples():
            car = career.loc[c.player_id] if c.player_id in career.index else None
            mine = awards[awards["player_id"] == c.player_id]["award"]
            titles = champions.player_titles(conn, int(c.player_id))
            comps.append({"player": c.player_name, "id": int(c.player_id), "season": c.season,
                          "age": int(c.age), "line": [round(float(getattr(c, f"pg_{f}")), 1) for f in FEATURES[:3]],
                          "career": None if car is None else [round(float(car["pts"] / car["gp"]), 1),
                                                              round(float(car["reb"] / car["gp"]), 1),
                                                              round(float(car["ast"] / car["gp"]), 1), int(car["gp"])],
                          "all_star": int((mine == "all_star").sum()), "all_nba": int((mine == "all_nba").sum()),
                          "mvp": int((mine == "mvp").sum()),
                          "titles": 0 if titles is None else len(titles)})
        out.append({"player": p.player_name, "id": int(p.player_id), "age": int(p.age), "seasons": int(p.n),
                    "team": p.team, "line": [round(float(getattr(p, f"pg_{f}")), 1) for f in FEATURES[:3]],
                    "comps": comps})
    return out
