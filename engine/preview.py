"""Game previews: a short card per upcoming game (the matchup, records, the
edge to watch) that leads into questions, each one a normal query: the teams'
key stats and history, the star matchups head to head, each star against the
other team, recent form.

Sources, all already stored: the schedule (engine/schedule.py), every team
result since 1946-47 (team_games), every player-game (games, playoff_games)
and positions from Basketball-Reference's season file (advanced).

What decides it: Dean Oliver's four factors (shooting, turnovers, offensive
rebounding, free throws), each team's offense against the other's defense this
season, ranked 1-30. The biggest gaps between a strength and the matching
weakness are the ones called out.
"""

import pandas as pd

from engine.vocab import CURRENT_SEASON

STATS = ["fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "tov", "pts", "min"]
FACTORS = {  # key: (label, higher is better for the offense)
    "efg": ("effective field-goal percentage", True),
    "tov_pct": ("turnover rate", False),
    "orb_pct": ("offensive rebounding", True),
    "ft_rate": ("free throws per shot", True),
}
GROUPS = {"PG": "guards", "SG": "guards", "G": "guards", "SF": "forwards", "PF": "forwards",
          "F": "forwards", "C": "centers"}


def _ordinal(n):
    n = int(n)
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _pct(v):
    return f"{v * 100:.1f}%"


# ---------------------------------------------------------------- teams

def team_profiles(conn, season=CURRENT_SEASON):
    """One row per team this season: four factors on offense and defense,
    points per 100 possessions both ways, pace, and ranks (1 = best)."""
    sid = f"2{season[:4]}"
    g = pd.read_sql(f"SELECT game_id, matchup, {', '.join(STATS)} FROM games WHERE season_id = ?",
                    conn, params=[sid])
    if g.empty:
        return pd.DataFrame()
    g["team"] = g["matchup"].str[:3]
    for c in STATS:
        g[c] = pd.to_numeric(g[c], errors="coerce").fillna(0)
    per_game = g.groupby(["game_id", "team"])[STATS].sum().reset_index()
    opp = per_game.rename(columns={"team": "opp", **{c: f"o_{c}" for c in STATS}})
    both = per_game.merge(opp, on="game_id")
    both = both[both["team"] != both["opp"]]
    t = both.groupby("team")[[*STATS, *[f"o_{c}" for c in STATS]]].sum()
    t["gp"] = both.groupby("team")["game_id"].nunique()

    def factors(p, o):
        return {
            "efg": (t[f"{p}fgm"] + 0.5 * t[f"{p}fg3m"]) / t[f"{p}fga"],
            "tov_pct": t[f"{p}tov"] / (t[f"{p}fga"] + 0.44 * t[f"{p}fta"] + t[f"{p}tov"]),
            "orb_pct": t[f"{p}oreb"] / (t[f"{p}oreb"] + t[f"{o}dreb"]),
            "ft_rate": t[f"{p}ftm"] / t[f"{p}fga"],
        }
    out = pd.DataFrame(index=t.index)
    for k, v in factors("", "o_").items():
        out[f"off_{k}"] = v
    for k, v in factors("o_", "").items():
        out[f"def_{k}"] = v
    poss = (t["fga"] - t["oreb"] + t["tov"] + 0.44 * t["fta"]
            + t["o_fga"] - t["o_oreb"] + t["o_tov"] + 0.44 * t["o_fta"]) / 2
    out["ortg"] = 100 * t["pts"] / poss
    out["drtg"] = 100 * t["o_pts"] / poss
    out["net"] = out["ortg"] - out["drtg"]
    out["pace"] = 48 * poss / (t["min"] / 5)
    out["gp"] = t["gp"]
    for k, (_, up) in FACTORS.items():
        # offense: higher is better unless it's turnovers; defense: the reverse
        out[f"off_{k}_rank"] = out[f"off_{k}"].rank(ascending=not up, method="min")
        out[f"def_{k}_rank"] = out[f"def_{k}"].rank(ascending=up, method="min")
    out["ortg_rank"] = out["ortg"].rank(ascending=False, method="min")
    out["drtg_rank"] = out["drtg"].rank(ascending=True, method="min")
    out["net_rank"] = out["net"].rank(ascending=False, method="min")
    return out


def key_factors(profiles, home, away, limit=2):
    """The biggest mismatches: [(sentence, gap)] where one side's offense is
    strong in a factor and the other's defense is weak in it."""
    found = []
    for off, dfn in ((home, away), (away, home)):
        if off not in profiles.index or dfn not in profiles.index:
            continue
        o, d = profiles.loc[off], profiles.loc[dfn]
        for k, (label, _) in FACTORS.items():
            o_rank, d_rank = o[f"off_{k}_rank"], d[f"def_{k}_rank"]
            # a strength (top 10) meeting a weakness (bottom 10)
            gap = (31 - o_rank) + d_rank - 31
            if o_rank <= 10 and d_rank >= 21:
                found.append((off, dfn, k, label, int(o_rank), int(d_rank), gap))
    found.sort(key=lambda f: -f[-1])
    return found[:limit]


# what to call each factor in a question ("Hawks offensive rebounding vs the
# Nuggets"), and how to say each side's number in the answer
FACTOR_WORDS = {"efg": "shooting", "tov_pct": "ball security", "orb_pct": "offensive rebounding",
                "ft_rate": "free throws"}
FACTOR_SAY = {
    "efg": ("shoot {v} on effective field-goal percentage", "allow opponents {v}"),
    "tov_pct": ("turn it over on just {v} of possessions", "force turnovers on only {v}"),
    "orb_pct": ("grab {v} of their own misses", "let opponents grab {v} of theirs"),
    "ft_rate": ("make {v} free throws per shot", "allow {v}"),
}


def best_factor(profiles, home, away):
    """(offense, defense, factor) with the biggest gap between one team's
    offense and the other's defense in the four factors, mismatch or not, so
    every game has one specific thing to watch."""
    best = None
    for off, dfn in ((home, away), (away, home)):
        if off not in profiles.index or dfn not in profiles.index:
            continue
        for k in FACTORS:
            gap = profiles.loc[dfn, f"def_{k}_rank"] - profiles.loc[off, f"off_{k}_rank"]
            if best is None or gap > best[0]:
                best = (gap, off, dfn, k)
    return best[1:] if best else None


SHRINK_GAMES = 8   # a team's battle record is pulled toward the league's by this many games
MIN_SWING = 0.12   # winning the battle has to lift the team's win % by this much


def _swing(d, team, battle, league):
    """How much winning this battle changes the team's chance of winning the
    game (win % when they win it minus win % when they lose it), pulled toward
    the league's swing when the team has few games on one side."""
    mine = d[d["team"] == team]
    won, lost = mine[mine[f"won_{battle}"]], mine[~mine[f"won_{battle}"]]
    lw, ll = league
    pw = (won["win"].sum() + SHRINK_GAMES * lw) / (len(won) + SHRINK_GAMES)
    pl = (lost["win"].sum() + SHRINK_GAMES * ll) / (len(lost) + SHRINK_GAMES)
    return float(pw - pl)


def deciding_factor(conn, profiles, home, away, d=None):
    """The one thing to watch in a game: the factor where one side's offense
    outranks the other's defense AND that battle decides games for these two
    teams. Score = rank gap x how much the battle swings their records, the
    team with the edge counting double (an edge in something that doesn't
    move its own record isn't one to watch; MIN_SWING). Returns
    {off, dfn, k, o_rank, d_rank, mismatch, swing, swing_off} or None."""
    from engine import team_profile as TP
    if home not in profiles.index or away not in profiles.index:
        return None
    d = TP.game_factors(conn) if d is None else d
    if d.empty:
        return None
    best = None
    for off, dfn in ((home, away), (away, home)):
        o, df_ = profiles.loc[off], profiles.loc[dfn]
        for k in FACTORS:
            b = TP.FACTOR_BATTLE[k]
            league = (float(d.loc[d[f"won_{b}"], "win"].mean()), float(d.loc[~d[f"won_{b}"], "win"].mean()))
            o_rank, d_rank = int(o[f"off_{k}_rank"]), int(df_[f"def_{k}_rank"])
            gap = d_rank - o_rank                      # >0: the offense is better than the defense
            s_off, s_dfn = _swing(d, off, b, league), _swing(d, dfn, b, league)
            swing = (2 * s_off + s_dfn) / 3
            score = max(gap, 0) * max(swing, 0) if s_off >= MIN_SWING else 0
            if best is None or score > best["score"] or (best["score"] == 0 and gap > best["gap"]):
                best = {"off": off, "dfn": dfn, "k": k, "o_rank": o_rank, "d_rank": d_rank,
                        "gap": gap, "swing": swing, "swing_off": s_off, "score": score,
                        "mismatch": o_rank <= 10 and d_rank >= 21}
    return best


def factor_text(profiles, off, dfn, k, names):
    """('The Hawks grab 31.2% of their own misses, 5th in the NBA.', ['The Nuggets
    let opponents grab 30.9% of theirs, 26th.', ...]): the answer, then analysis."""
    o, d = profiles.loc[off], profiles.loc[dfn]
    fmt = (lambda v: f"{v:.3f}") if k == "ft_rate" else _pct
    o_say, d_say = FACTOR_SAY[k]
    answer = f"The {names[off]} {o_say.format(v=fmt(o[f'off_{k}']))}, {_ordinal(o[f'off_{k}_rank'])} in the NBA."
    analysis = [f"The {names[dfn]} {d_say.format(v=fmt(d[f'def_{k}']))}, {_ordinal(d[f'def_{k}_rank'])}."]
    if o[f"off_{k}_rank"] <= 10 and d[f"def_{k}_rank"] >= 21:
        analysis.append(f"That's the clearest mismatch in this game: {EDGE_NOTE[k]}.")
    elif o[f"off_{k}_rank"] < d[f"def_{k}_rank"]:
        analysis.append("It's the biggest gap between the two, though not a glaring one.")
    return answer, analysis


EDGE_NOTE = {"efg": "if the shots fall, this is where it tilts",
             "tov_pct": "extra possessions from turnovers could swing it",
             "orb_pct": "second chances could be the difference",
             "ft_rate": "getting to the line could decide a close one"}


def key_stats(profiles, a, b, names):
    """(sentences, table rows, chart) comparing two teams this season."""
    pa, pb = profiles.loc[a], profiles.loc[b]
    lines = [f"The {names[off]} are {_ordinal(o_rank)} in {label} on offense; the {names[dfn]} "
             f"are {_ordinal(d_rank)} at defending it."
             for off, dfn, k, label, o_rank, d_rank, _ in key_factors(profiles, a, b)]
    if not lines:
        lines = ["No big mismatch between them this season.",
                 f"The {names[a] if pa['pace'] > pb['pace'] else names[b]} play faster, so pace is the thing "
                 "to watch." if abs(pa["pace"] - pb["pace"]) >= 2 else
                 "It likely comes down to shooting on the night."]
    rows = []
    for label, col, fmt, rank in (
            ("Points per 100 possessions", "ortg", "{:.1f}", "ortg_rank"),
            ("Allowed per 100 possessions", "drtg", "{:.1f}", "drtg_rank"),
            ("Effective FG%", "off_efg", "pct", "off_efg_rank"),
            ("Effective FG% allowed", "def_efg", "pct", "def_efg_rank"),
            ("Turnover rate", "off_tov_pct", "pct", "off_tov_pct_rank"),
            ("Offensive rebounding", "off_orb_pct", "pct", "off_orb_pct_rank"),
            ("Free throws per shot", "off_ft_rate", "{:.3f}", "off_ft_rate_rank"),
            ("Pace", "pace", "{:.1f}", None)):
        f = (lambda v: _pct(v)) if fmt == "pct" else (lambda v, f=fmt: f.format(v))
        rows.append({"stat": label,
                     a: f(pa[col]) + (f", {_ordinal(pa[rank])}" if rank else ""),
                     b: f(pb[col]) + (f", {_ordinal(pb[rank])}" if rank else "")})
    chart = {"type": "pairs", "then": a, "now": b, "items": [
        {"label": "Points per 100 possessions", "then": round(pa["ortg"], 1), "now": round(pb["ortg"], 1)},
        {"label": "Allowed per 100 possessions", "then": round(pa["drtg"], 1), "now": round(pb["drtg"], 1)},
        {"label": "Effective FG%", "then": round(pa["off_efg"] * 100, 1), "now": round(pb["off_efg"] * 100, 1)},
        {"label": "Turnover rate (%)", "then": round(pa["off_tov_pct"] * 100, 1), "now": round(pb["off_tov_pct"] * 100, 1)},
        {"label": "Offensive rebounding (%)", "then": round(pa["off_orb_pct"] * 100, 1), "now": round(pb["off_orb_pct"] * 100, 1)},
        {"label": "Pace", "then": round(pa["pace"], 1), "now": round(pb["pace"], 1)}]}
    return lines, rows, chart


# ---------------------------------------------------------------- history

def head_to_head(conn, home_id, away_id):
    """Every regular-season meeting of the two franchises: DataFrame with
    season, game_date, winner side ('home_team' = the franchise listed first),
    each side's points and abbreviation as it was then. Latest first."""
    tg = pd.read_sql("SELECT season, game_id, game_date, team_id, team, wl, pts FROM team_games "
                     "WHERE team_id IN (?, ?)", conn, params=[int(home_id), int(away_id)])
    a = tg[tg["team_id"] == int(home_id)]
    b = tg[tg["team_id"] == int(away_id)]
    m = a.merge(b, on=["game_id", "season", "game_date"], suffixes=("_a", "_b"))
    return m.sort_values("game_date", ascending=False).reset_index(drop=True)


def meetings(conn, game_ids, names):
    """This season's meetings explained: for each game the score, what decided
    it (the battle the winner won by the widest margin, scaled by how much
    each battle usually varies) and each side's top scorer; then what the
    winners had in common. names: {abbr: nickname}."""
    from engine import team_profile as TP
    if not game_ids:
        return [], ""
    d = TP.game_factors(conn)
    if d.empty:
        return [], ""
    d = d[d["game_id"].isin(game_ids)]
    g = pd.read_sql(f"SELECT game_id, player_name, matchup, pts FROM games WHERE game_id IN ({','.join('?' * len(game_ids))})",
                    conn, params=list(game_ids))
    dates = pd.read_sql(f"SELECT game_id, game_date FROM team_games WHERE game_id IN ({','.join('?' * len(game_ids))})",
                        conn, params=list(game_ids)).drop_duplicates("game_id")
    dates["date"] = pd.to_datetime(dates["game_date"], format="mixed")
    spread = {"efg": 0.06, "tov": 0.035, "orb": 0.08, "ftr": 0.08}
    out, won, shown = [], {k: 0 for k in spread}, {}
    for gid in game_ids:
        rows = d[(d["game_id"] == gid) & d["win"]]
        if rows.empty:
            continue
        r = rows.iloc[0]
        W, L = names.get(r["team"], r["team"]), names.get(r["opp"], r["opp"])
        edge = {"efg": (r["efg"] - r["o_efg"]) / spread["efg"], "tov": (r["o_tov"] - r["tov"]) / spread["tov"],
                "orb": (r["orb"] - r["o_orb"]) / spread["orb"], "ftr": (r["ftr"] - r["o_ftr"]) / spread["ftr"]}
        for k, v in edge.items():
            won[k] += v > 0
        # the winner's two biggest edges, each scaled by how much it usually varies
        say = {"efg": f"out-shot them {r['efg']:.0%} to {r['o_efg']:.0%} (effective FG)",
               "tov": f"turned it over less ({r['tov']:.0%} of plays to {r['o_tov']:.0%})",
               "orb": f"won the glass ({r['orb']:.0%} of their misses back to {r['o_orb']:.0%})",
               "ftr": f"made more free throws ({int(r['ftm'])} to {int(r['o_ftm'])})"}
        edges = [k for k in sorted(edge, key=lambda kk: -edge[kk]) if edge[k] > 0][:2]
        for k in edges:
            shown[k] = shown.get(k, 0) + 1
        say = f"the {W} " + " and ".join(say[k] for k in edges) if edges else f"the {W} won without a clear edge"
        top = {}
        for team in (r["team"], r["opp"]):
            gg = g[(g["game_id"] == gid) & (g["matchup"].str[:3] == team)].sort_values("pts", ascending=False)
            if len(gg):
                top[team] = f"{names.get(team, team)}: {gg.iloc[0]['player_name']} {int(gg.iloc[0]['pts'])}"
        when = dates.loc[dates["game_id"] == gid, "date"]
        out.append({"date": when.iloc[0].strftime("%b %-d") if len(when) else "",
                    "score": f"{W} {int(r['pts'])}, {L} {int(r['o_pts'])}", "winner": r["team"],
                    "key": say, "scorers": [top.get(r["team"], ""), top.get(r["opp"], "")]})
    n = len(out)
    if not n:
        return [], ""
    # the common thread: the edge that shows up most among those named above
    label = {"efg": "out-shot the other side", "tov": "turned it over less", "orb": "won the glass", "ftr": "made more free throws"}
    out.sort(key=lambda m: m["date"])
    if n < 2 or not shown:
        return out, ""          # one game: its own edges say it
    best = max(shown, key=lambda k: shown[k])
    winners = {m["winner"] for m in out}
    who = f"the {names.get(next(iter(winners)), '')}" if len(winners) == 1 else "the winner"
    common = (f"The common thread: {who} {label[best]} in {shown[best]} of the {n} meetings." if shown[best] >= 2 else "")
    out.sort(key=lambda m: m["date"])
    return out, common


# ---------------------------------------------------------------- players

def key_players(conn, team, limit=5, season=CURRENT_SEASON):
    """The team's top players this season by minutes per game (6+ games),
    with per-game lines and a position group from Basketball-Reference."""
    from engine import advanced as A
    sid = f"2{season[:4]}"
    g = pd.read_sql("SELECT player_id, player_name, game_date, matchup, min, pts, reb, ast "
                    "FROM games WHERE season_id = ?", conn, params=[sid])
    if g.empty:
        return pd.DataFrame()
    g["date"] = pd.to_datetime(g["game_date"], format="mixed")
    g = g.sort_values("date")
    last_team = g.groupby("player_id")["matchup"].last().str[:3]
    mine = g[g["player_id"].isin(last_team[last_team == team].index)]
    mine = mine[mine["matchup"].str[:3] == team]
    p = mine.groupby(["player_id", "player_name"]).agg(
        gp=("pts", "size"), mpg=("min", "mean"), ppg=("pts", "mean"),
        rpg=("reb", "mean"), apg=("ast", "mean")).reset_index()
    p = p[p["gp"] >= 6].sort_values("mpg", ascending=False).head(limit)
    try:
        pos = pd.read_sql("SELECT key, pos FROM advanced WHERE season = ?", conn, params=[season])
        pos = dict(zip(pos["key"], pos["pos"]))
    except pd.errors.DatabaseError:
        pos = {}
    p["pos"] = [str(pos.get(A.key(n), "")).split("-")[0] for n in p["player_name"]]
    p["group"] = p["pos"].map(GROUPS)
    return p.reset_index(drop=True)


STAR_PPG = 24          # scoring like this this season makes a star without the honors yet
# How long an honor keeps someone a star, in seasons back from last season
# (1 = last season): bigger honors last longer. Two All-Star picks inside the
# All-Star window count; one doesn't (Lauri Markkanen, Norman Powell).
SUNSET = {"mvp": 6, "all_nba_1st": 5, "all_nba_2nd": 4, "all_nba_3rd": 3, "all_star": 3}


def honors_count(conn, season=CURRENT_SEASON):
    """{player_id: {"recent": bool, "all_nba": career All-NBA count}}: whether
    an honor still makes him a star (SUNSET), and his résumé for ranking."""
    start = int(season[:4])
    ago = lambda s: start - int(str(s)[:4])
    out = {}

    def rec(pid):
        return out.setdefault(pid, {"recent": False, "all_nba": 0, "all_star_recent": 0})
    try:
        for pid, award, s in conn.execute(
                "SELECT player_id, award, season FROM player_awards WHERE award IN ('mvp', 'all_star')"):
            r = rec(pid)
            if award == "mvp" and ago(s) <= SUNSET["mvp"]:
                r["recent"] = True
            if award == "all_star" and ago(s) <= SUNSET["all_star"]:
                r["all_star_recent"] += 1
        for pid, team, s in conn.execute("SELECT player_id, team, season FROM all_nba WHERE player_id IS NOT NULL"):
            r = rec(int(pid))
            r["all_nba"] += 1
            if ago(s) <= SUNSET.get(f"all_nba_{team}", 3):
                r["recent"] = True
    except Exception:
        return out
    for r in out.values():
        if r["all_star_recent"] >= 2:
            r["recent"] = True
    return out


def stars(players, honors):
    """The stars among a team's key players: a recent enough MVP, All-NBA team
    or pair of All-Star picks (SUNSET), or 24+ points a game this season (Cooper
    Flagg before his first All-Star game). Ranked by this season's scoring plus
    1.5 per career All-NBA team, so Jokic leads Denver even when Jamal Murray
    outscores him."""
    if players.empty:
        return players
    hon = players["player_id"].map(lambda p: honors.get(p, {}))
    keep = hon.map(lambda h: bool(h.get("recent"))) | (players["ppg"] >= STAR_PPG)
    out = players[keep].copy()
    out["prominence"] = out["ppg"] + 1.5 * hon[keep].map(lambda h: h.get("all_nba", 0))
    return out.sort_values("prominence", ascending=False)


def player_vs_player(conn, a_id, b_id):
    """Games both played against each other: (regular season frame, playoff
    frame), each with a's and b's points/rebounds/assists, a's result, date."""
    out = []
    for table in ("games", "playoff_games"):
        try:
            g = pd.read_sql(f"SELECT game_id, game_date, player_id, matchup, wl, pts, reb, ast "
                            f"FROM {table} WHERE player_id IN (?, ?)", conn,
                            params=[int(a_id), int(b_id)])
        except pd.errors.DatabaseError:
            out.append(pd.DataFrame())
            continue
        a = g[g["player_id"] == int(a_id)]
        b = g[g["player_id"] == int(b_id)]
        m = a.merge(b, on="game_id", suffixes=("_a", "_b"))
        m = m[m["matchup_a"].str[:3] != m["matchup_b"].str[:3]]
        out.append(m)
    return out[0], out[1]


def player_vs_team(conn, player_id, team_id):
    """A player's regular-season games against a franchise (under any name)."""
    ids = pd.read_sql("SELECT game_id FROM team_games WHERE team_id = ?", conn,
                      params=[int(team_id)])["game_id"]
    g = pd.read_sql("SELECT game_id, matchup, wl, pts, reb, ast FROM games WHERE player_id = ?",
                    conn, params=[int(player_id)])
    g = g[g["game_id"].isin(set(ids))]
    return g[g["matchup"].str[-3:] == g["matchup"].str[-3:]]  # all rows; kept for clarity


# ---------------------------------------------------------------- the article

def _gate(candidates):
    """Keep the questions the parser reads as intended, with no skipped words,
    so every button on a preview answers."""
    from engine.parser import parse, unread_words
    out = []
    for question, category in candidates:
        got, _ = parse(question)
        if got == category and not unread_words(question, got) and question not in out:
            out.append(question)
    return out


_CONTEXT = {"key": None, "value": None}


def _season_context(conn, projections):
    """next_questions.context, worked out once per database rather than per game."""
    from engine import next_questions as N
    key = (conn.execute("PRAGMA database_list").fetchone()[2], conn.execute("SELECT COUNT(*), MAX(rowid) FROM games").fetchone(), len(str(projections)))
    if _CONTEXT["key"] != key:
        try:
            _CONTEXT.update(key=key, value=N.context(conn, projections))
        except Exception:
            _CONTEXT.update(key=key, value=None)
    return _CONTEXT["value"]


def build(conn, game):
    """A preview card for one schedule row: the matchup, one line on where
    the edge is, and the questions worth asking about this game (each one
    runs as a normal query)."""
    from engine import team_seasons as T
    from engine.vocab import TEAMS
    home, away = game["home"], game["away"]
    hname, aname = game["home_name"], game["away_name"]
    table = T.seasons(conn)
    now = table[table["season"] == CURRENT_SEASON].set_index("team")

    def rec(t):
        if t not in now.index:
            return "0-0"
        return f"{int(now.loc[t, 'wins'])}-{int(now.loc[t, 'losses'])}"

    when = pd.Timestamp(game["start_utc"]).tz_convert("America/New_York")
    time_text = when.strftime("%a %b %-d, %-I:%M %p ET")
    word = lambda t, fallback: (TEAMS.get(t) or [fallback.lower()])[0].title() \
        if not (TEAMS.get(t) or [""])[0][:1].isdigit() else TEAMS[t][0]
    aw, hw = word(away, aname), word(home, hname)

    # one line: what decides this game. The factor where one side's offense
    # meets a weaker defense and that battle swings both teams' records
    # (deciding_factor); said only when it's a real mismatch or it really
    # decides their games
    from engine import team_profile as TP
    profiles = team_profiles(conn)
    d = TP.game_factors(conn) if len(profiles) else pd.DataFrame()
    pick = deciding_factor(conn, profiles, home, away, d) if len(profiles) else None
    edge = ""
    n = {home: hname, away: aname}
    if pick and pick["score"] > 0 and (pick["mismatch"] or pick["swing"] >= 0.25):
        off, dfn, k = pick["off"], pick["dfn"], pick["k"]
        label = FACTORS[k][0]
        against = (f"the {n[dfn]} allow the {_ordinal(31 - pick['d_rank'])}-worst" if pick["d_rank"] >= 21
                   else f"the {n[dfn]} are {_ordinal(pick['d_rank'])} at stopping it")
        edge = f"Edge to watch: the {n[off]} are {_ordinal(pick['o_rank'])} in {label}; {against}."
        bt = TP.battle(TP.team_report(conn, off, d), TP.FACTOR_BATTLE[k])
        if bt:
            edge += f" The {n[off]} are {TP.record_text(bt)}."

    # last season's playoff series between them, if there was one: a rematch's story
    from engine import recap as R
    past = R.last_meeting(conn, away, home, CURRENT_SEASON)
    recap = None
    if past:
        called = lambda t: n[t]
        recap = {"title": f"Last time in the playoffs: the {n[past['winner']]} won the {R.year(past['season'])} "
                          f"{past['round']}, {past['w']}-{past['l']}",
                 "lines": R.lines(past, called),
                 "games": [{"date": pd.Timestamp(x["date"]).strftime("%b %-d"),
                            "score": f"{n[x['winner']]} {x['w']}-{x['l']}",
                            "scorers": " · ".join(x["scorers"])} for x in past["games"]]}

    # the questions
    # the one specific thing to watch, as a question: "Hawks offensive rebounding vs the Nuggets"
    words = {home: hw, away: aw}
    qs = ([(f"{words[pick['off']]} {FACTOR_WORDS[pick['k']]} vs the {words[pick['dfn']]}", "team_matchup")]
          if pick else [(f"{aw} vs {hw} key stats", "team_matchup")])

    matchup, qs = qs, []
    if past:
        qs.insert(0, (f"What decided the {R.year(past['season'])} Finals?" if past["round"] == "Finals"
                      else f"{aw} vs {hw} playoff recap", "series_recap"))

    # this season's meetings, oldest first, from each side ("W", "L"): shown as
    # chips by the team names
    meet = head_to_head(conn, game["home_id"], game["away_id"])
    meet = meet[meet["season"] == CURRENT_SEASON].sort_values("game_date")
    home_series = ["W" if wl == "W" else "L" for wl in meet["wl_a"]]
    nick = {home: hname, away: aname}
    for t, nm in ((home, hname), (away, aname)):
        nick[t] = nm
    meet_list, meet_key = meetings(conn, list(meet["game_id"]), nick)
    away_series = ["L" if r == "W" else "W" for r in home_series]
    # player questions only about stars (stars() below): nobody asks about a
    # role player's head-to-head. A team with none gets team questions.
    honors = honors_count(conn)
    hp = stars(key_players(conn, home, limit=8), honors)
    ap = stars(key_players(conn, away, limit=8), honors)
    # what's special about this game: a star who's out, a star facing his old team
    from engine import next_questions as N
    c = _season_context(conn, N.stored(conn))
    met, pairs, special = [], [], []
    for side, team, opp, other in ((ap, away, home, hw), (hp, home, away, aw)):
        for p in side.head(3).itertuples():
            q = (c or {"people": {}})["people"].get(p.player_name)
            if q and q["out"] and q["missed"] >= 2:
                special.append((f"{words[team]} without {p.player_name}", "without"))
            if conn.execute("SELECT 1 FROM games WHERE player_id = ? AND substr(matchup, 1, 3) = ? LIMIT 1", (int(p.player_id), opp)).fetchone():
                special.append((f"{p.player_name} record vs the {other}", "record"))
    qs += special
    if len(hp) and len(ap):
        pairs.append((ap.iloc[0], hp.iloc[0]))
        for group in ("guards", "forwards", "centers"):
            a_, h_ = ap[ap["group"] == group], hp[hp["group"] == group]
            if len(a_) and len(h_):
                pairs.append((a_.iloc[0], h_.iloc[0]))
        seen = set()
        for a, h in pairs:
            ids = (a["player_id"], h["player_id"])
            if ids in seen:
                continue
            seen.add(ids)
            reg, po = player_vs_player(conn, *ids)
            if len(reg) + len(po):
                met.append((f"{a['player_name']} vs {h['player_name']} head to head", "player_h2h"))
    # the two best players' meetings, each one's biggest nights against this
    # opponent, then whatever stands out about them now (engine/next_questions.py).
    # His record against the team says the same as their meetings, so it's only
    # asked about a former team.
    qs += met[:1]
    qs += [(f"{p['player_name']}'s highest scoring games against the {opp}", "best_games")
           for side, opp in ((ap, hw), (hp, aw)) if len(side) for p in [side.iloc[0]]]
    if c:
        # those are about this game: his season in general comes after
        about = ("award_race", "breakout", "clutch", "recent_games", "compare_at_age", "all_time")
        rest = [x for side in (ap, hp) if len(side) for x in N.for_player(side.iloc[0]["player_name"], c) if x[2] in about and x[0] >= 6.5]
        rest += [x for t in (away, home) for x in N.for_team(t, c) if x[2] in ("power_rankings", "season_wins", "team_form") and x[0] >= 6]
        qs += [(q, cat) for _, q, cat in sorted(rest, key=lambda x: -x[0])]
    qs += matchup
    # no more than two of a kind, so the row stays varied
    varied, kinds = [], {}
    for q, cat in qs:
        kinds[cat] = kinds.get(cat, 0) + 1
        if kinds[cat] <= (1 if cat in ("award_race", "team_form", "power_rankings", "season_wins", "clutch", "recent_games") else 2):
            varied.append((q, cat))
    questions = _gate(varied)[:8]

    return {
        "id": f"game-{game['game_id']}",
        "game_id": str(game["game_id"]),
        "title": f"{aname} at {hname}",
        "start_utc": game["start_utc"],
        "time": time_text,
        "status": game.get("status_text", ""),
        "arena": game.get("arena", ""),
        "home": {"abbr": home, "name": f"{game['home_city']} {hname}", "record": rec(home),
                 "logo": f"/img/teams/{home}.svg", "series": home_series},
        "away": {"abbr": away, "name": f"{game['away_city']} {aname}", "record": rec(away),
                 "logo": f"/img/teams/{away}.svg", "series": away_series},
        "edge": edge,
        "recap": recap,
        "meetings": meet_list, "meetings_key": meet_key,
        "questions": questions,
    }


def previews(conn, days=2):
    """Previews for the games in the next `days` days not yet finished."""
    from engine import schedule as S
    games = S.upcoming(conn, days=days)
    return [build(conn, g) for _, g in games.iterrows()]
