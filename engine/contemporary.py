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


def trajectories(conn, limit=8, shots=True):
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
        # the closest dozen, then lean toward names people know: a close match
        # who became an All-Star or MVP is a more telling comparison than an
        # equally close one nobody remembers
        cands = cands.assign(dist=dist).sort_values("dist").head(12)
        cands = cands[cands["dist"] <= max(2 * cands["dist"].iloc[0], 0.6)]
        fame = cands["player_id"].map(lambda i: _fame(awards, i))
        cands = cands.assign(score=cands["dist"] - FAME_WEIGHT * np.log1p(fame)).sort_values("score").head(3)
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
                          "titles": 0 if titles is None else len(titles),
                          "mpg": round(float(c.pg_min), 1)})
        mine_now = season_shooting(conn, int(p.player_id), CURRENT_SEASON)
        for comp in comps:
            comp["shooting"] = season_shooting(conn, comp["id"], comp["season"])
            if shots:
                comp["shots"] = shot_compare(conn, int(p.player_id), p.player_name, comp)
        out.append({"player": p.player_name, "id": int(p.player_id), "age": int(p.age), "seasons": int(p.n),
                    "team": p.team, "line": [round(float(getattr(p, f"pg_{f}")), 1) for f in FEATURES[:3]],
                    "mpg": round(float(p.pg_min), 1), "season": CURRENT_SEASON, "shooting": mine_now,
                    "comps": comps})
    return out


FAME_WEIGHT = 0.35
SHOTS_MAX_AGE = 7          # this season's shot charts for these cards: refreshed weekly


def _fame(awards, player_id):
    mine = awards[awards["player_id"] == player_id]["award"]
    return (int((mine == "all_star").sum()) + 2 * int((mine == "all_nba").sum())
            + 4 * int((mine == "mvp").sum()))


def season_shooting(conn, player_id, season):
    """One season's shooting from his game logs: attempts a game (FGA, 3PA,
    FTA) and splits (FG%, 3P%, FT%, true shooting). Three-point attempts are
    in the logs from 1979-80; before that 3PA and 3P% are None."""
    sid = int("2" + season[:4])
    row = conn.execute("SELECT COUNT(*), SUM(fgm), SUM(fga), SUM(fg3m), SUM(fg3a), SUM(ftm), SUM(fta), SUM(pts) "
                       "FROM games WHERE player_id = ? AND season_id = ?", (player_id, sid)).fetchone()
    gp, fgm, fga, fg3m, fg3a, ftm, fta, pts = row
    if not gp or not fga:
        return None
    three = season >= "1979-80" and fg3a is not None
    ratio = lambda a, b: round(a / b, 3) if b else None
    return {"gp": gp, "fga": round(fga / gp, 1), "fg3a": round(fg3a / gp, 1) if three else None,
            "fta": round((fta or 0) / gp, 1),
            "fg_pct": ratio(fgm, fga), "fg3_pct": ratio(fg3m, fg3a) if three else None,
            "ft_pct": ratio(ftm, fta), "ts_pct": ratio(pts, 2 * (fga + 0.44 * (fta or 0)))}


AREA_PHRASE = {"At the rim": "shots at the rim", "Rest of the paint": "short paint shots",
               "Mid-range": "mid-range shots", "Corner 3": "corner threes",
               "Above-the-break 3": "above-the-break threes"}


def _last(name):
    """Surname without a suffix: "Jr." / "III" don't make a name."""
    parts = [w for w in name.split() if w.rstrip(".") not in ("Jr", "Sr", "II", "III", "IV")]
    return parts[-1] if parts else name


def shot_compare(conn, player_id, name, comp):
    """Where the young player shoots this season against where the comparison
    shot in the same season of his career: five zones (share of shots, points
    per shot), the two-color hex map, and one sentence. None before 1996-97
    (no shot charts) or when either chart can't be had. This season's chart is
    fetched at most weekly; the old one once, ever."""
    from engine import shots as S
    season = comp["season"]
    if season < S.FIRST_SHOT_SEASON:
        return None
    import time
    from engine.fetch import offline
    try:
        for pid, ssn, age in ((player_id, CURRENT_SEASON, SHOTS_MAX_AGE), (comp["id"], season, 0)):
            if not offline() and not S._fresh(conn, f"shots:{pid}:{ssn}", ssn, age):
                S.ensure_shots(conn, pid, ssn, max_age_days=age)
                time.sleep(0.6)      # gentle on NBA.com when several are new
        conn.commit()
        a, _ = S.load(conn, player_id, CURRENT_SEASON)
        b, _ = S.load(conn, comp["id"], season)
    except Exception:
        return None
    if len(a) < 100 or len(b) < 100:
        return None
    aa, bb = S.by_area(a), S.by_area(b)
    areas = [{"area": x.area, "a_share": round(float(x.share), 3), "b_share": round(float(y.share), 3),
              "a_fg": None if x.fga < 10 else round(float(x.fg_pct), 3),
              "b_fg": None if y.fga < 10 else round(float(y.fg_pct), 3)}
             for x, y in zip(aa.itertuples(), bb.itertuples())]
    la, lb = _last(name), _last(comp["player"])
    # the two biggest differences in where they shoot
    diffs = sorted(areas, key=lambda r: -abs(r["a_share"] - r["b_share"]))[:2]
    bits = []
    for r in diffs:
        if abs(r["a_share"] - r["b_share"]) < 0.03:
            continue
        more, less = (la, lb) if r["a_share"] > r["b_share"] else (lb, la)
        hi, lo = max(r["a_share"], r["b_share"]), min(r["a_share"], r["b_share"])
        bits.append(f"{more} takes more {AREA_PHRASE.get(r['area'], r['area'].lower())} ({hi:.0%} of his shots to {lo:.0%})")
    pa, pb = float(a["pts"].mean()), float(b["pts"].mean())
    text = ("; ".join(bits) + ". " if bits else "They pick their spots alike. ") + \
           f"Points per shot: {la} {pa:.2f}, {lb} {pb:.2f}."
    text = text[0].upper() + text[1:]
    return {"season": season, "a_shots": len(a), "b_shots": len(b),
            "a_pps": round(pa, 2), "b_pps": round(pb, 2), "areas": areas, "text": text,
            "radius": S.HEX_RADIUS, "hexes": S.compare_hexes(a, b, min_shots=8)}
