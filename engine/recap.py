"""What decided a playoff series, from its box scores.

    series(conn, "NYK", "SAS", "2025-26")

Points scored by twos, threes and free throws add up exactly to the margin, so
the biggest of the three is where the series was won. A series of close games
is described by those instead: over five one-possession games a total says
little.
"""

import pandas as pd

from engine.discipline import _key

CLOSE = 5
ROUND = {4: "Finals", 3: "conference finals", 2: "second round", 1: "first round"}


def _games(conn, a, b, season):
    p = pd.read_sql("SELECT * FROM playoff_games WHERE season_id = ? AND (matchup LIKE ? OR matchup LIKE ?)",
                    conn, params=[f"4{season[:4]}", f"%{a}%{b}%", f"%{b}%{a}%"])
    if p.empty:
        return p
    p["team"] = p["matchup"].str[:3]
    return p


def series(conn, a, b, season):
    """The recap, or None if they didn't meet that postseason."""
    p = _games(conn, a, b, season)
    if p.empty:
        return None
    stats = ["pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "tov"]
    g = p.groupby(["game_date", "game_id", "team", "wl"], as_index=False)[stats].sum()
    games = []
    for (day, gid), d in g.groupby(["game_date", "game_id"]):
        w, l = d[d["wl"] == "W"], d[d["wl"] == "L"]
        if len(w) != 1 or len(l) != 1:
            return None
        top = p[p["game_id"] == gid].sort_values("pts", ascending=False).drop_duplicates("team")
        games.append({"date": day, "winner": w["team"].iloc[0], "w": int(w["pts"].iloc[0]), "l": int(l["pts"].iloc[0]),
                      "scorers": [f"{r.player_name} {int(r.pts)}" for r in top.itertuples()]})
    wins = {t: sum(x["winner"] == t for x in games) for t in (a, b)}
    winner = max(wins, key=wins.get)
    loser = b if winner == a else a
    if wins[winner] == wins[loser]:
        return None
    tot = g.groupby("team")[stats].sum()
    gap = lambda s: float(tot.loc[winner, s] - tot.loc[loser, s])
    parts = {"threes": 3 * gap("fg3m"), "twos": 2 * (gap("fgm") - gap("fg3m")), "free throws": gap("ftm")}
    def star(team, prefer=None):
        t = p[p["team"] == team]
        s = t.groupby("player_name").agg(gp=("pts", "size"), pts=("pts", "mean"), reb=("reb", "mean"), ast=("ast", "mean"),
                                         fgm=("fgm", "sum"), fga=("fga", "sum"))
        s = s[s["gp"] >= len(games) / 2].sort_values("pts", ascending=False)
        name = next((n for n in s.index if prefer and _key(n) == _key(prefer)), s.index[0])
        r = s.loc[name]
        return {"player": name, "pts": float(r["pts"]), "reb": float(r["reb"]), "ast": float(r["ast"]),
                "fg": float(r["fgm"] / r["fga"]) if r["fga"] else None}
    last = conn.execute("SELECT game_id FROM playoff_games WHERE season_id = ? ORDER BY game_date DESC, game_id DESC LIMIT 1",
                        (f"4{season[:4]}",)).fetchone()[0]
    ids = set(p["game_id"])
    final = last in ids
    rnd = "Finals" if final else None
    if not final:
        digit = str(p["game_id"].iloc[0])[7:8]          # 004 25 00 [round] [series] [game]
        rnd = ROUND.get(int(digit)) if season >= "2001-02" and digit.isdigit() else "playoffs"
    mvp = None
    if final:
        try:
            row = conn.execute("SELECT player_name FROM player_awards WHERE award = 'finals_mvp' AND season = ?",
                               (season,)).fetchone()
            mvp = row[0] if row else None
        except Exception:
            pass
    close = [x for x in games if x["w"] - x["l"] <= CLOSE]
    return {"season": season, "round": rnd, "winner": winner, "loser": loser, "w": wins[winner], "l": wins[loser],
            "games": games, "margin": gap("pts"), "parts": parts, "extra_shots": gap("fga"), "oreb": gap("oreb"),
            "tov": gap("tov"), "stars": {winner: star(winner, mvp), loser: star(loser)}, "mvp": mvp,
            "close": len(close), "close_won": sum(x["winner"] == winner for x in close),
            "close_points": sum(x["w"] - x["l"] for x in close if x["winner"] == winner)}


def decided(r, name):
    """One or two sentences: what decided it. name(team) -> "Knicks"."""
    w, l = name(r["winner"]), name(r["loser"])
    n = len(r["games"])
    big = max(r["parts"], key=lambda k: r["parts"][k])
    source = f"The {w} outscored the {l} by {r['parts'][big]:.0f} on {big}" if r["parts"][big] > 0 else ""
    if r["close"] * 2 >= n and r["close_won"] * 2 > r["close"] and r["close_won"] >= 2:
        return (f"Close games: {r['close']} of the {n} were decided by {CLOSE} points or fewer, and the {w} won "
                f"{r['close_won']} of them by a combined {r['close_points']} points.")
    if r["margin"] <= 0:
        return f"The {w} won {r['w']} games despite being outscored by {-r['margin']:.0f} over the series."
    up = {k: v for k, v in r["parts"].items() if v > 0}
    down = {k: -v for k, v in r["parts"].items() if v < 0}
    if sum(down.values()) > 0.5 * sum(up.values()):
        return (f"The {w} outscored the {l} by {sum(up.values()):.0f} on {' and '.join(up)}, just enough to cover "
                f"{sum(down.values()):.0f} the other way on {' and '.join(down)}.")
    rest = f", and by {r['margin']:.0f} in all" if r["margin"] > 0 else ""
    return f"{source}{rest}."


def star_line(s):
    shot = f" on {s['fg']:.0%} shooting" if s["fg"] else ""
    return f"{s['player']} averaged {s['pts']:.1f} points, {s['reb']:.1f} rebounds and {s['ast']:.1f} assists{shot}."


def year(season):
    """The calendar year a season's Finals are played in: "2025-26" -> 2026."""
    return int(season[:4]) + 1


def finals(conn, season):
    """The recap of one season's Finals, or None."""
    from engine import christmas
    pair = christmas.finals(conn).get(season)
    return series(conn, *pair, season) if pair else None


def lines(r, name):
    """The recap in short sentences: what decided it, then the two best players."""
    out = [decided(r, name)]
    w, l = r["stars"][r["winner"]], r["stars"][r["loser"]]
    out.append(("Finals MVP " if r["mvp"] and _key(r["mvp"]) == _key(w["player"]) else "") + star_line(w))
    out.append(f"For the {name(r['loser'])}, {star_line(l)}")
    return out


def last_meeting(conn, a, b, season):
    """Their series in last season's playoffs (`season` is the current one), or None."""
    y = int(season[:4]) - 1
    try:
        return series(conn, a, b, f"{y}-{str(y + 1)[-2:]}")
    except Exception:
        return None
