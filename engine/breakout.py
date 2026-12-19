"""Scoring explosions: who is scoring a lot more than last season, and why.

A player's points a game is the product of three things:

    points a game = minutes x shots per minute x points per shot

where a "shot" is a field-goal attempt or a trip to the line (FGA + 0.44 FTA,
the usual possession weight for free throws). So a jump in scoring splits
into more minutes, more shots per minute (a bigger role in the offense) and
more points per shot (better shooting). Each part's share of the jump is its
share of the change in log terms, which adds up to 100%.

From the stored game logs (games): this season against last season, or
against his career before when last season was short.
"""

import math

import pandas as pd

from engine.vocab import CURRENT_SEASON

MIN_GAMES_NOW = 12
MIN_GAMES_THEN = 30


def _sid(season):
    return "2" + season[:4]          # games.season_id is text: "22026"


def _prev(season):
    y = int(season[:4]) - 1
    return f"{y}-{str(y + 1)[-2:]}"


def line(df):
    """Per game: points, minutes, shots (FGA + 0.44 FTA), FGA, 3PA, FTA and
    true shooting, for a set of games."""
    n = len(df)
    if not n:
        return None
    shots = df["fga"].sum() + 0.44 * df["fta"].sum()
    return {"gp": n, "pts": df["pts"].mean(), "min": df["min"].mean(), "shots": shots / n,
            "fga": df["fga"].mean(), "fg3a": df["fg3a"].mean(), "fta": df["fta"].mean(),
            "ts": df["pts"].sum() / (2 * shots) if shots else float("nan"),
            "pps": df["pts"].sum() / shots if shots else float("nan")}


def split(then, now):
    """Each part's share of the scoring change: minutes, shots per minute,
    points per shot (log shares, adding up to 1)."""
    parts = {"minutes": now["min"] / then["min"],
             "volume": (now["shots"] / now["min"]) / (then["shots"] / then["min"]),
             "efficiency": now["pps"] / then["pps"]}
    total = math.log(now["pts"] / then["pts"]) if then["pts"] and now["pts"] else 0
    if not total:
        return {k: 0.0 for k in parts}
    return {k: math.log(v) / total for k, v in parts.items()}


def player(conn, player_id, season=CURRENT_SEASON):
    """{now, then, then_label, split, last10, best} or None without enough games."""
    g = pd.read_sql("SELECT season_id, game_date, matchup, pts, reb, ast, min, fga, fg3a, fta FROM games "
                    "WHERE player_id = ? AND min > 0", conn, params=[player_id])
    if g.empty:
        return None
    g["date"] = pd.to_datetime(g["game_date"], format="mixed")
    now_g = g[g["season_id"] == _sid(season)].sort_values("date")
    if len(now_g) < 5:
        return None
    prev = g[g["season_id"] == _sid(_prev(season))]
    if len(prev) >= MIN_GAMES_THEN:
        then_g, label = prev, "last season"
    else:
        then_g, label = g[g["season_id"] < _sid(season)], "his career before"
    if len(then_g) < 10:
        return None
    now, then = line(now_g), line(then_g)
    best = now_g.sort_values("pts", ascending=False).head(3)
    return {"now": now, "then": then, "then_label": label, "split": split(then, now),
            "last10": line(now_g.tail(10)),
            "best": [{"pts": int(r.pts), "date": r.date.strftime("%b %-d"), "matchup": r.matchup}
                     for r in best.itertuples()]}


def league(conn, season=CURRENT_SEASON, limit=8):
    """The biggest scoring jumps this season: players with MIN_GAMES_NOW games
    now and MIN_GAMES_THEN last season, by points a game gained."""
    cols = "player_id, player_name, season_id, pts, min, fga, fg3a, fta"
    g = pd.read_sql(f"SELECT {cols} FROM games WHERE season_id IN (?, ?) AND min > 0", conn,
                    params=[_sid(season), _sid(_prev(season))])
    out = []
    for (pid, name), d in g.groupby(["player_id", "player_name"]):
        now_g, then_g = d[d["season_id"] == _sid(season)], d[d["season_id"] == _sid(_prev(season))]
        if len(now_g) < MIN_GAMES_NOW or len(then_g) < MIN_GAMES_THEN:
            continue
        now, then = line(now_g), line(then_g)
        if now["pts"] < 15:
            continue
        out.append({"player_id": int(pid), "player": name, "now": now, "then": then,
                    "jump": now["pts"] - then["pts"], "split": split(then, now)})
    return sorted(out, key=lambda r: -r["jump"])[:limit]


def main_reason(sp):
    """'more shots' / 'more minutes' / 'better shooting': the biggest part."""
    k = max(sp, key=lambda k: sp[k])
    return {"minutes": "more minutes", "volume": "more shots", "efficiency": "better shooting"}[k]


def jump(conn, player_id, season=CURRENT_SEASON):
    """Points a game gained over last season (None without enough games)."""
    b = player(conn, player_id, season)
    return None if not b or b["then_label"] != "last season" else b["now"]["pts"] - b["then"]["pts"]
