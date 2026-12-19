"""Leaderboards: one table for any stat, players or teams, this season or
careers, per game or totals. The web app's Leaders tab picks from CATALOG
(searchable) and calls board().

Sources, all stored: this season's player totals (league_stats), career
totals (career_totals), Basketball-Reference's advanced stats (advanced),
team results and box scores (team_games, games; engine/preview.py).

Qualifying rules, said in each board's note:
- per-game boards: half the games the busiest player has played this season;
  400 games for careers
- percentages: minimum attempts (this season per game, careers in total)
"""

import math

import pandas as pd

from engine.vocab import CURRENT_SEASON

# key: (label, group, kinds it can be shown for, words people search with)
CATALOG = {
    "pts": ("Points", "Scoring", "pc", "points scoring ppg scorers"),
    "reb": ("Rebounds", "Rebounding", "pc", "rebounds boards rpg rebounding"),
    "oreb": ("Offensive rebounds", "Rebounding", "pc", "offensive rebounds oreb boards second chance"),
    "dreb": ("Defensive rebounds", "Rebounding", "pc", "defensive rebounds dreb boards"),
    "ast": ("Assists", "Playmaking", "pc", "assists apg dimes passing"),
    "tov": ("Turnovers", "Playmaking", "pc", "turnovers giveaways tov"),
    "stl": ("Steals", "Defense", "pc", "steals spg defense"),
    "blk": ("Blocks", "Defense", "pc", "blocks bpg rim protection defense"),
    "fg3m": ("Threes made", "Shooting", "pc", "threes 3pm three pointers made triples"),
    "fg_pct": ("Field-goal %", "Shooting", "pc", "field goal percentage fg% shooting efficiency"),
    "fg3_pct": ("Three-point %", "Shooting", "pc", "three point percentage 3p% shooting"),
    "ft_pct": ("Free-throw %", "Shooting", "pc", "free throw percentage ft% foul shooting"),
    "ts_pct": ("True shooting %", "Shooting", "p", "true shooting ts% efficiency"),
    "min": ("Minutes", "Volume", "pc", "minutes mpg playing time"),
    "plus_minus": ("Plus-minus", "Impact", "p", "plus minus +/- point differential on court"),
    "dd2": ("Double-doubles", "Scoring", "p", "double doubles"),
    "td3": ("Triple-doubles", "Scoring", "p", "triple doubles"),
    "per": ("PER", "Advanced", "p", "per player efficiency rating advanced"),
    "ws": ("Win Shares", "Advanced", "pc", "win shares ws advanced"),
    "bpm": ("Box Plus/Minus", "Advanced", "pc", "bpm box plus minus advanced"),
    "vorp": ("VORP", "Advanced", "pc", "vorp value over replacement advanced"),
    "usg_pct": ("Usage rate", "Advanced", "p", "usage usg% advanced"),
    # teams
    "t_wins": ("Wins", "Record", "t", "wins record standings"),
    "t_pct": ("Win %", "Record", "t", "win percentage record standings"),
    "t_margin": ("Point differential", "Record", "t", "point differential margin plus minus point diff"),
    "t_net": ("Net rating", "Ratings", "t", "net rating point differential per 100"),
    "t_ortg": ("Offensive rating", "Ratings", "t", "offensive rating offense points per 100"),
    "t_drtg": ("Defensive rating", "Ratings", "t", "defensive rating defense points allowed"),
    "t_pace": ("Pace", "Ratings", "t", "pace possessions tempo speed"),
    "t_efg": ("Effective FG%", "Four factors", "t", "effective field goal shooting efg"),
    "t_tov": ("Turnover rate", "Four factors", "t", "turnover rate ball security"),
    "t_orb": ("Offensive rebounding %", "Four factors", "t", "offensive rebounding second chances oreb"),
    "t_ftr": ("Free throws per shot", "Four factors", "t", "free throw rate getting to the line"),
    "t_def_efg": ("Opponent effective FG%", "Four factors", "t", "opponent shooting defense efg allowed"),
    "t_def_tov": ("Turnovers forced", "Four factors", "t", "forced turnovers defense"),
    "t_def_orb": ("Opponent offensive rebounding %", "Four factors", "t", "defensive rebounding boards allowed"),
}
PCT = {"fg_pct": ("fgm", "fga", 8, 2000), "fg3_pct": ("fg3m", "fg3a", 4, 750),
       "ft_pct": ("ftm", "fta", 3, 1200), "ts_pct": (None, "fga", 10, 3000)}
ADVANCED = {"per", "ws", "bpm", "vorp", "usg_pct"}
LOWER_BETTER = {"tov", "t_drtg", "t_tov", "t_def_efg", "t_def_orb"}
CAREER_MIN_GAMES = 400


def catalog():
    """[{key, label, group, kinds, words}] for the web app's searchable picker."""
    return [{"key": k, "label": v[0], "group": v[1], "kinds": v[2], "words": v[3]} for k, v in CATALOG.items()]


def _ts(df):
    return df["pts"] / (2 * (df["fga"] + 0.44 * df["fta"])).where(df["fga"] + df["fta"] > 0)


def board(conn, stat="pts", who="players", scope="season", per="game", limit=25):
    """{"title", "note", "columns", "rows", "value"} for one leaderboard."""
    if stat not in CATALOG:
        raise ValueError(f"Unknown stat {stat}.")
    label = CATALOG[stat][0]
    # rate stats that only mean something season by season (true shooting, PER):
    # no career board, so a career request shows this season's
    if scope == "career" and "c" not in CATALOG[stat][2] and "p" in CATALOG[stat][2]:
        scope = "season"
    if who == "teams" or stat.startswith("t_"):
        return _teams(conn, stat, limit)
    if stat in ADVANCED:
        return _advanced(conn, stat, scope, limit)
    if scope == "career":
        return _career(conn, stat, per, limit)
    df = pd.read_sql("SELECT * FROM league_stats", conn)
    df = df[df["gp"] > 0].copy()
    season = df["season"].iloc[0] if len(df) else CURRENT_SEASON
    note = []
    if stat in PCT:
        made, att, per_game, _ = PCT[stat]
        # enough attempts a game, over enough games (2 hot games isn't a season)
        min_games = math.ceil(df["gp"].max() * 0.5)
        df = df[(df[att] / df["gp"] >= per_game) & (df["gp"] >= min_games)]
        df["value"] = _ts(df) if stat == "ts_pct" else df[stat]
        note.append(f"{per_game}+ {att.upper()} a game, {min_games}+ games")
        per = "pct"
    elif per == "game" and stat not in ("dd2", "td3"):
        min_games = math.ceil(df["gp"].max() * 0.5)
        df = df[df["gp"] >= min_games]
        df["value"] = df[stat] / df["gp"]
        note.append(f"{min_games}+ games")
    else:
        df["value"] = df[stat]
        per = "total"
    df = df.sort_values("value", ascending=stat in LOWER_BETTER).head(limit)
    rows = [{"rank": i + 1, "player_id": int(r.player_id), "name": r.player_name, "team": r.team_abbreviation,
             "gp": int(r.gp), "value": round(float(r.value), 3)} for i, r in enumerate(df.itertuples())]
    return {"title": f"{label}{' per game' if per == 'game' else ''}, {season}", "stat": stat, "per": per,
            "note": " · ".join(note), "rows": rows, "kind": "players"}


def _career(conn, stat, per, limit):
    label = CATALOG[stat][0]
    df = pd.read_sql("SELECT * FROM career_totals", conn)
    df = df[df["gp"] > 0].copy()
    note = []
    if stat in PCT:
        made, att, _, total = PCT[stat]
        df = df[df[att] >= total]
        df["value"] = _ts(df) if stat == "ts_pct" else df[made] / df[att]
        note.append(f"{total:,}+ {att.upper()}")
        per = "pct"
    elif per == "game":
        df = df[df["gp"] >= CAREER_MIN_GAMES]
        df["value"] = df[stat] / df["gp"]
        note.append(f"{CAREER_MIN_GAMES}+ games")
    else:
        df["value"] = df[stat]
    df = df[df["value"].notna()].sort_values("value", ascending=stat in LOWER_BETTER).head(limit)
    rows = [{"rank": i + 1, "player_id": int(r.player_id), "name": r.player_name, "team": "",
             "gp": int(r.gp), "value": round(float(r.value), 3)} for i, r in enumerate(df.itertuples())]
    note.append("regular season; steals, blocks and turnovers were first counted in the 1970s")
    return {"title": f"Career {label.lower()}{' per game' if per == 'game' else ''}", "stat": stat, "per": per,
            "note": " · ".join(note), "rows": rows, "kind": "players"}


def _advanced(conn, stat, scope, limit):
    from engine import advanced as A
    label = CATALOG[stat][0]
    df = pd.read_sql("SELECT * FROM advanced", conn)
    df = df[df[stat].notna()]
    if scope == "career":
        if stat in ("ws", "vorp"):
            g = df.groupby("key").agg(name=("player", "last"), value=(stat, "sum"), gp=("g", "sum"))
        else:
            df = df.assign(w=df[stat] * df["mp"])
            g = df.groupby("key").agg(name=("player", "last"), w=("w", "sum"), mp=("mp", "sum"), gp=("g", "sum"))
            g = g[g["gp"] >= CAREER_MIN_GAMES]
            g["value"] = g["w"] / g["mp"]
        g = g.sort_values("value", ascending=False).head(limit).reset_index()
        rows = [{"rank": i + 1, "player_id": None, "name": r.name, "team": "", "gp": int(r.gp),
                 "value": round(float(r.value), 3)} for i, r in enumerate(g.itertuples())]
        return {"title": f"Career {label}", "stat": stat, "per": "total", "kind": "players", "rows": rows,
                "note": "Basketball-Reference's numbers" + ("" if stat in ("ws", "vorp") else
                                                           f" · minutes-weighted, {CAREER_MIN_GAMES}+ games")}
    now = df[df["season"] == CURRENT_SEASON]
    now = now[now["mp"] >= max(200, now["mp"].max() * 0.4)]
    now = now.sort_values(stat, ascending=False).head(limit)
    rows = [{"rank": i + 1, "player_id": None, "name": r.player, "team": r.team, "gp": int(r.g),
             "value": round(float(getattr(r, stat)), 3)} for i, r in enumerate(now.itertuples())]
    asof = conn.execute("SELECT refreshed_on FROM refresh_log WHERE key = 'advanced_asof'").fetchone()
    return {"title": f"{label}, {CURRENT_SEASON}", "stat": stat, "per": "total", "kind": "players", "rows": rows,
            "note": "Basketball-Reference's numbers" + (f" as of {asof[0]}" if asof else "")
                    + " · 40% of the most minutes anyone has played"}


def _teams(conn, stat, limit):
    from engine import preview as PV
    from engine import team_seasons as T
    from engine import champions
    label = CATALOG[stat][0]
    table = T.season_table(T.load(conn))
    now = table[table["season"] == CURRENT_SEASON].set_index("team")
    prof = PV.team_profiles(conn)
    names = champions.team_names(conn)
    col = {"t_wins": now["wins"], "t_pct": now["pct"], "t_margin": now["net"],
           "t_net": prof.get("net"), "t_ortg": prof.get("ortg"), "t_drtg": prof.get("drtg"),
           "t_pace": prof.get("pace"), "t_efg": prof.get("off_efg"), "t_tov": prof.get("off_tov_pct"),
           "t_orb": prof.get("off_orb_pct"), "t_ftr": prof.get("off_ft_rate"),
           "t_def_efg": prof.get("def_efg"), "t_def_tov": prof.get("def_tov_pct"),
           "t_def_orb": prof.get("def_orb_pct")}[stat]
    s = col.dropna().sort_values(ascending=stat in LOWER_BETTER).head(limit)
    rows = []
    for i, (abbr, v) in enumerate(s.items()):
        rec = f"{int(now.loc[abbr, 'wins'])}-{int(now.loc[abbr, 'losses'])}" if abbr in now.index else ""
        rows.append({"rank": i + 1, "team": abbr, "name": champions.team_name(names, abbr, CURRENT_SEASON),
                     "record": rec, "value": round(float(v), 4), "logo": f"/img/teams/{abbr}.svg"})
    pct = stat in ("t_pct", "t_efg", "t_tov", "t_orb", "t_def_efg", "t_def_tov", "t_def_orb")
    return {"title": f"{label}, {CURRENT_SEASON}", "stat": stat, "per": "pct" if pct else "total",
            "kind": "teams", "rows": rows,
            "note": "Point differential is the average margin a game; ratings are per 100 possessions"
                    if stat in ("t_margin", "t_net", "t_ortg", "t_drtg") else ""}


EAST = {"ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DET", "IND", "MIA", "MIL", "NYK", "ORL", "PHI", "TOR", "WAS"}
WEST = {"DAL", "DEN", "GSW", "HOU", "LAC", "LAL", "MEM", "MIN", "NOP", "OKC", "PHX", "POR", "SAC", "SAS", "UTA"}


def standings(conn, season=CURRENT_SEASON):
    """{"east": [...], "west": [...]}: each team's record, win %, games back of
    the conference leader, last 10, current streak and average margin."""
    from engine import champions
    from engine import team_seasons as T
    games = T.load(conn)
    g = games[games["season"] == season].copy()
    if g.empty:
        return {"east": [], "west": [], "season": season}
    g["date"] = pd.to_datetime(g["game_date"], format="mixed")
    g = g.sort_values("date")
    names = champions.team_names(conn)
    rows = []
    for team, tg in g.groupby("team"):
        # a game in progress is stored before it has a result: count finished games only
        tg = tg[tg["wl"].isin(["W", "L"])]
        wl = list(tg["wl"])
        w, l = wl.count("W"), wl.count("L")
        last10 = wl[-10:]
        streak = 0
        for r in reversed(wl):
            if r != wl[-1]:
                break
            streak += 1
        rows.append({"team": team, "name": champions.team_name(names, team, season),
                     "logo": f"/img/teams/{team}.svg", "w": w, "l": l,
                     "pct": round(w / (w + l), 3) if w + l else 0.0,
                     "l10": f"{last10.count('W')}-{last10.count('L')}",
                     "streak": f"{wl[-1]}{streak}" if wl else "",
                     "margin": round(float(tg["plus_minus"].mean()), 1)})
    out = {"season": season}
    for conf, members in (("east", EAST), ("west", WEST)):
        teams = sorted([r for r in rows if r["team"] in members], key=lambda r: (-r["pct"], -r["w"]))
        if teams:
            lead = teams[0]
            for i, r in enumerate(teams):
                r["rank"] = i + 1
                gb = ((lead["w"] - r["w"]) + (r["l"] - lead["l"])) / 2
                r["gb"] = "–" if gb == 0 else (f"{gb:.1f}".rstrip("0").rstrip("."))
        out[conf] = teams
    return out
