"""Christmas Day games: finalists who weren't on them, Finals rematches and previews.

Every number is counted from team_games (December 25), playoff_games (who met
in each Finals) and the schedule (this year's games before they're played).
"""

import pandas as pd

from engine.vocab import CURRENT_SEASON


def _label(year):
    return f"{year}-{str(year + 1)[-2:]}"


def finals(conn):
    """{season: (champion, runner-up)} as team abbreviations: the two teams in
    each season's last playoff game. Kept until the playoff games change."""
    from engine.frames import cached
    return cached(conn, "finals", ["playoff_games"], lambda: _finals(conn))


def _finals(conn):
    p = pd.read_sql("SELECT DISTINCT season_id, game_date, game_id, matchup, wl FROM playoff_games", conn)
    p["season"] = p["season_id"].map(lambda s: _label(int(str(s)[1:])))
    out = {}
    for season, g in p.groupby("season"):
        g = g.sort_values(["game_date", "game_id"])
        last = g[g["game_id"] == g["game_id"].iloc[-1]]
        win = last[last["wl"] == "W"]["matchup"]
        if len(win):
            out[season] = (win.iloc[0][:3], win.iloc[0][-3:])
    return out


def _ids(conn):
    """{(abbreviation, season): team id}: a team keeps its id when it moves."""
    return {(t, s): i for t, s, i in conn.execute("SELECT DISTINCT team, season, team_id FROM team_games")}


def games(conn):
    """Every Christmas game played: season, winner and loser (id, abbreviation), score."""
    t = pd.read_sql("SELECT season, game_id, team_id, team, wl, pts FROM team_games "
                    "WHERE substr(game_date, 6, 5) = '12-25' AND wl IS NOT NULL", conn)
    w, l = t[t["wl"] == "W"], t[t["wl"] == "L"]
    return w.merge(l, on=["season", "game_id"], suffixes=("", "_l"))


def today_games(conn):
    """This season's Christmas schedule, played or not: [(away, home), ...]."""
    day = f"{CURRENT_SEASON[:4]}-12-25"
    try:
        return conn.execute("SELECT away, home FROM schedule WHERE date_est = ? ORDER BY start_utc", (day,)).fetchall()
    except Exception:
        return []


def facts(conn):
    """Everything the story counts, or None without the data."""
    fin, ids, day = finals(conn), _ids(conn), games(conn)
    if not fin or day.empty:
        return None
    cur = CURRENT_SEASON
    slate = today_games(conn)
    rematches, previews, left_out, chances = [], [], [], 0
    unseen, seasons_done = [], []       # that same season's finalists with no Christmas game
    pair = lambda a, b, s: frozenset((ids.get((a, s)), ids.get((b, s))))
    seasons = sorted(set(day["season"]) | ({cur} if slate else set()))
    for season in seasons:
        mine = day[day["season"] == season]
        playing = set(mine["team_id"]) | set(mine["team_id_l"])
        pairs = {frozenset((r.team_id, r.team_id_l)): r for r in mine.itertuples()}
        if season == cur and slate:
            playing |= {ids.get((t, cur)) for g in slate for t in g}
            for a, h in slate:
                pairs.setdefault(pair(a, h, cur), None)
        last = _label(int(season[:4]) - 1)
        if last in fin:
            champ, other = fin[last]
            key = pair(champ, other, last)
            if key in pairs:
                g = pairs[key]
                rematches.append({"season": season, "year": int(season[:4]), "champ": champ, "other": other,
                                  "score": f"{int(g.pts)}-{int(g.pts_l)}" if g else None,
                                  "champ_won": (g.team_id == ids.get((champ, last))) if g else None})
            chances += 2
            for team, role in ((champ, "champion"), (other, "runner-up")):
                if ids.get((team, last)) not in playing:
                    left_out.append({"season": season, "year": int(season[:4]), "team": team, "last": last, "role": role})
        if season in fin:
            seasons_done.append(season)
            for team, role in zip(fin[season], ("champion", "runner-up")):
                if ids.get((team, season)) not in playing:
                    unseen.append({"season": season, "year": int(season[:4]), "team": team, "role": role})
            champ, other = fin[season]
            g = pairs.get(pair(champ, other, season))
            if g is not None:
                previews.append({"season": season, "year": int(season[:4]), "champ": champ, "other": other,
                                 "score": f"{int(g.pts)}-{int(g.pts_l)}", "winner": g.team,
                                 "champ_won": g.team_id == ids.get((champ, season))})
    champs = []
    for season in sorted(set(day["season"])):
        last = _label(int(season[:4]) - 1)
        if last in fin:
            i = ids.get((fin[last][0], last))
            mine = day[(day["season"] == season) & ((day["team_id"] == i) | (day["team_id_l"] == i))]
            champs += [bool(r.team_id == i) for r in mine.itertuples()]
    return {"games": len(day), "seasons": len(set(day["season"])), "first": min(day["season"]), "slate": slate,
            "rematches": rematches, "previews": previews, "left_out": left_out, "chances": chances,
            "unseen": unseen, "seasons_done": seasons_done,
            "champ_w": sum(champs), "champ_l": len(champs) - sum(champs),
            "finals_count": len([s for s in fin if s in set(day["season"])])}


FIVE_GAMES = 2008       # the first Christmas with five games, every year since
TOP = 5                 # "snubbed": one of the best records that morning, and no game
MIN_PLAYED = 10         # games a team, before Christmas, for its record to mean anything


def odds(conn):
    """How often teams with and without a Christmas game reached the Finals and
    won, since five games a year: every team, then only those with a top-TOP
    record that morning. Also this season's top teams without a game."""
    fin, ids, day = finals(conn), _ids(conn), games(conn)
    t = pd.read_sql("SELECT season, team_id, team, game_date, wl FROM team_games WHERE season >= ?", conn,
                    params=[_label(FIVE_GAMES)])
    rows, snubbed, ranked = [], [], 0
    slate = {ids.get((x, CURRENT_SEASON)) for g in today_games(conn) for x in g}
    for season, g in t.groupby("season"):
        mine = day[day["season"] == season]
        on = set(mine["team_id"]) | set(mine["team_id_l"]) | (slate if season == CURRENT_SEASON else set())
        if not on:
            continue
        before = g[g["game_date"] < f"{season[:4]}-12-25"]
        played = before.groupby("team_id").size()
        rank = ((before["wl"] == "W").groupby(before["team_id"]).mean().rank(ascending=False, method="min")
                if len(played) and played.median() >= MIN_PLAYED else pd.Series(dtype=float))
        if season == CURRENT_SEASON:
            top = rank[rank <= TOP].sort_values()
            snubbed = [g[g["team_id"] == i]["team"].iloc[-1] for i in top.index if i not in on]
        if season not in fin:
            continue
        ranked += len(rank) > 0
        champ, other = (ids.get((x, season)) for x in fin[season])
        for i in g["team_id"].unique():
            rows.append({"on": i in on, "top": bool(rank.get(i, 99) <= TOP), "title": i == champ, "finals": i in (champ, other)})
    if not rows:
        return None
    df = pd.DataFrame(rows)

    def rate(d):
        return {"teams": len(d), "titles": int(d["title"].sum()), "finals": int(d["finals"].sum())}
    return {"all": {on: rate(df[df["on"] == on]) for on in (True, False)},
            "top": {on: rate(df[df["top"] & (df["on"] == on)]) for on in (True, False)}, "seasons": ranked, "snubbed": snubbed}
