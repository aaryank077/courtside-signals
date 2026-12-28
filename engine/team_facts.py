"""Teams from every angle, all from box scores: any stat and where it ranks,
records in any situation, streaks, biggest nights, titles and playoff history,
a franchise's own leaders, rosters and last night's scores. Also the single-game
records and playoff averages for players that come from the same tables.

One table does the work: `box`, a row per team per game since 1946-47 with both
teams' totals. A stat is only used from the season it was fully recorded (SINCE),
and an answer that covers less than all of history says so.
"""

import pandas as pd

from engine.leaders import EAST, WEST
from engine.vocab import CURRENT_SEASON, TEAMS

YEAR = int(CURRENT_SEASON[:4])
SUMS = ["min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf", "pts"]
CLOSE = 5
MIN_SPLIT = 5           # games before a split is ranked against other teams'

# key: (label, how it reads: "avg" a game / "pct" / "rate" per 100, low is better, first season recorded)
STATS = {
    "pts": ("points", "avg", False, 1946), "opp_pts": ("points allowed", "avg", True, 1946), "margin": ("average margin", "margin", False, 1946),
    "reb": ("rebounds", "avg", False, 1973), "oreb": ("offensive rebounds", "avg", False, 1984), "dreb": ("defensive rebounds", "avg", False, 1984),
    "ast": ("assists", "avg", False, 1973), "stl": ("steals", "avg", False, 1984), "blk": ("blocks", "avg", False, 1984), "tov": ("turnovers", "avg", True, 1984),
    "pf": ("fouls", "avg", True, 1973), "fg3m": ("threes", "avg", False, 1980), "fg3a": ("three-point attempts", "avg", False, 1984),
    "fgm": ("field goals", "avg", False, 1946), "fga": ("shots", "avg", False, 1973), "ftm": ("free throws", "avg", False, 1946), "fta": ("free-throw attempts", "avg", False, 1950),
    "fg_pct": ("from the field", "pct", False, 1973), "fg3_pct": ("from three", "pct", False, 1984), "ft_pct": ("at the line", "pct", False, 1950),
    "efg_pct": ("effective field-goal percentage", "pct", False, 1984), "ts_pct": ("true shooting", "pct", False, 1973),
    "opp_fg_pct": ("allowed from the field", "pct", True, 1973), "opp_fg3_pct": ("allowed from three", "pct", True, 1984),
    "ortg": ("points per 100 possessions", "rate", False, 1984), "drtg": ("points allowed per 100 possessions", "rate", True, 1984),
    "net": ("net rating", "margin", False, 1984), "pace": ("possessions a game", "avg", False, 1984),
}
PARTS = {"fg_pct": ("fgm", "fga"), "fg3_pct": ("fg3m", "fg3a"), "ft_pct": ("ftm", "fta"), "opp_fg_pct": ("o_fgm", "o_fga"), "opp_fg3_pct": ("o_fg3m", "o_fg3a")}


def _label(y):
    return f"{int(y)}-{str(int(y) + 1)[-2:]}"


def box(conn):
    """Every team's every regular-season game, both sides' totals. Kept until the games change."""
    from engine.frames import cached
    return cached(conn, "team_box", ["games", "team_games"], lambda: _box(conn))


def _box(conn):
    sums = ", ".join(f"SUM({k}) AS {k}" for k in SUMS)
    t = pd.read_sql(f"SELECT game_id, substr(matchup, 1, 3) AS team, substr(matchup, -3) AS opp, {sums} FROM games GROUP BY game_id, team", conn)
    g = pd.read_sql("SELECT season, game_id, game_date, team_id, team, matchup, wl, pts AS final, plus_minus AS margin FROM team_games WHERE wl IN ('W', 'L')", conn)
    t = g.merge(t, on=["game_id", "team"], how="left")
    t["y"], t["date"] = t["season"].str[:4].astype(int), pd.to_datetime(t["game_date"])
    t["pts"], t["home"] = t["final"], ~t.pop("matchup").str.contains("@", regex=False)
    o = t[["game_id", "team", "team_id", *SUMS]].rename(columns={"team": "opp", "team_id": "opp_id", **{k: f"o_{k}" for k in SUMS}})
    t = t.drop(columns=["opp"]).merge(o, on="game_id")
    t = t[t["team"] != t["opp"]].drop(columns=["season", "game_date", "final"])
    for k in SUMS:
        t[k], t[f"o_{k}"] = t[k].astype("float32"), t[f"o_{k}"].astype("float32")
    t = t.sort_values(["team_id", "date", "game_id"]).reset_index(drop=True)
    t["rest"] = t.groupby(["team_id", "y"])["date"].diff().dt.days
    return t


def _poss(t):
    one = lambda x: t[f"{x}fga"] + 0.44 * t[f"{x}fta"] - t[f"{x}oreb"] + t[f"{x}tov"]
    return (one("") + one("o_")) / 2


def value(t, stat, by):
    """The stat for each group of games: totals first, then the division."""
    g = lambda s: s.groupby(by).sum(min_count=1)
    n = t.groupby(by if isinstance(by, list) else [by]).size() if isinstance(by, list) else t.groupby(by).size()
    if stat in PARTS:
        made, tried = PARTS[stat]
        return g_div(t, made, tried, by)
    if stat == "efg_pct":
        s = t.groupby(by)[["fgm", "fg3m", "fga"]].sum()
        return (s["fgm"] + 0.5 * s["fg3m"]) / s["fga"]
    if stat == "ts_pct":
        s = t.groupby(by)[["pts", "fga", "fta"]].sum()
        return s["pts"] / (2 * (s["fga"] + 0.44 * s["fta"]))
    if stat in ("ortg", "drtg", "net", "pace"):
        s = t.assign(poss=_poss(t)).groupby(by)[["pts", "o_pts", "poss", "min"]].sum()
        if stat == "pace":
            return 48 * s["poss"] / (s["min"] / 5)
        return 100 * {"ortg": s["pts"], "drtg": s["o_pts"], "net": s["pts"] - s["o_pts"]}[stat] / s["poss"]
    col = {"opp_pts": "o_pts"}.get(stat, stat)
    return t.groupby(by)[col].sum() / n


def g_div(t, made, tried, by):
    s = t.groupby(by)[[made, tried]].sum()
    return s[made] / s[tried]


def shown(stat, v):
    kind = STATS[stat][1]
    return f"{100 * v:.1f}%" if kind == "pct" else f"{v:+.1f}" if kind == "margin" else f"{v:.1f}"


def _says(stat, v, past=False):
    """"score 115.2 points a game", "shoot 36.1% from three"."""
    label, kind, _, _ = STATS[stat]
    if stat in ("fg_pct", "fg3_pct", "ft_pct"):
        return f"{'shot' if past else 'shoot'} {shown(stat, v)} {label}"
    if stat in ("opp_fg_pct", "opp_fg3_pct"):
        return f"{'allowed' if past else 'allow'} {shown(stat, v)} shooting {label.split('allowed ')[1]}"
    if stat in ("efg_pct", "ts_pct", "margin", "net"):
        return f"{'had' if past else 'have'} {'an' if label[0] in 'ae' else 'a'} {label} of {shown(stat, v)}"
    if stat == "opp_pts":
        return f"{'allowed' if past else 'allow'} {v:.1f} points a game"
    if stat in ("ortg", "drtg"):
        return f"{('scored' if past else 'score') if stat == 'ortg' else ('allowed' if past else 'allow')} {v:.1f} points per 100 possessions"
    if stat == "pace":
        return f"{'played' if past else 'play'} at {v:.1f} possessions a game"
    return f"{'averaged' if past else 'average'} {v:.1f} {label}"


# ---------------------------------------------------------------- narrowing down

MONTHS = "January February March April May June July August September October November December".split()


def narrow(t, f, everyone=None):
    """The games that fit the filters, and how that reads after the answer: " at home in December"."""
    said = []
    if f.get("home_away") in ("home", "away"):
        t = t[t["home"] == (f["home_away"] == "home")]
        said.append("at home" if f["home_away"] == "home" else "on the road")
    if f.get("result"):
        t = t[t["wl"] == f["result"]]
        said.append("in wins" if f["result"] == "W" else "in losses")
    if f.get("close"):
        t = t[t["margin"].abs() <= CLOSE]
        said.append(f"in games decided by {CLOSE} or less")
    if f.get("overtime"):
        t = t[t["min"] >= 262]            # five players for 53 minutes, give or take a rounded box score
        said.append("in overtime games")
    if f.get("back_to_back"):
        t = t[t["rest"] == 1]
        said.append("on the second night of back-to-backs")
    if f.get("opponent"):
        t = t[t["opp"] == f["opponent"]]
        said.append(f"against the {_nick(f['opponent'])}")
    if f.get("conference"):
        t = t[t["opp"].isin(EAST if f["conference"] == "east" else WEST)]
        said.append(f"against the {f['conference'].title()}")
    if f.get("quality"):
        e = t if everyone is None else everyone
        pct = (e["wl"] == "W").groupby([e["team"], e["y"]]).mean()
        over = pd.Series([pct.get((o, y), 0.5) for o, y in zip(t["opp"], t["y"])], index=t.index)
        t = t[over > 0.5] if f["quality"] == "winning" else t[over < 0.5]
        said.append(f"against {f['quality']} teams")
    if f.get("month"):
        t = t[t["date"].dt.month == f["month"]]
        said.append(f"in {MONTHS[f['month'] - 1]}")
    for key, keep, word in (("since", lambda d: d >= pd.Timestamp(f["since"]), "since"), ("until", lambda d: d < pd.Timestamp(f["until"]), "before")):
        if f.get(key):
            t = t[keep(t["date"])]
            said.append(f"{word} {pd.Timestamp(f[key]).strftime('%b %-d, %Y')}")
    return t, "".join(f" {x}" for x in said)


def _nick(team):
    from engine.next_questions import nick
    return nick(team)


def _then(conn):
    from engine.handlers import _nicks
    return _nicks(conn)


def _when(y):
    return "this season" if y == YEAR else f"in {_label(y)}"


def _nth(n):
    from engine.upcoming import ordinal
    return ordinal(int(n))


def _record(t):
    return int((t["wl"] == "W").sum()), int((t["wl"] == "L").sum())


def _season_of(params, default=YEAR):
    return int(params["season"][:4]) if params.get("season") else default


def _fail(text):
    from engine.handlers import QueryError
    raise QueryError(text)


def _id(t, team):
    """The franchise behind a code, by its latest use."""
    q = t[t["team"] == team]
    if q.empty:
        _fail("That team isn't in the data.")
    return int(q.sort_values("date")["team_id"].iloc[-1])


# ---------------------------------------------------------------- the answers

def team_stat(conn, p):
    """One team's number, and where it ranks: for a season, or season by season."""
    t, stat, f = box(conn), p["stat"], p.get("filters") or {}
    label, _, low, since = STATS[stat]
    who, then = _id(t, p["team"]), _then(conn)
    if p.get("by_season"):
        own, how = narrow(t[(t["team_id"] == who) & (t["y"] >= since)], f, t)
        v, league = value(own, stat, "y"), value(narrow(t[t["y"] >= since], f, t)[0], stat, ["y", "team"])
        rank = league.groupby("y").rank(ascending=low, method="min")
        code = own.groupby("y")["team"].last()
        top = v.idxmin() if low else v.idxmax()
        now = f" They're at {shown(stat, v[YEAR])} this season." if YEAR in v.index and top != YEAR else ""
        table = pd.DataFrame([{"season": _label(y), "team": then(code[y], _label(y)), "value": shown(stat, v[y]), "league_rank": int(rank[(y, code[y])])} for y in sorted(v.index, reverse=True)])
        out = [f"Since {_label(since)}, when this was first fully recorded."] if since > 1946 else []
        return {"answer": f"The {_nick(p['team'])}{how} were best in {_label(top)}: {shown(stat, v[top])}.{now}" if stat not in ("margin", "net") else
                f"The {_nick(p['team'])}' best {label}{how} was {shown(stat, v[top])}, in {_label(top)}.{now}", "analysis": out, "table": table}
    y = _season_of(p)
    if y < since:
        _fail(f"Team {label} weren't fully recorded until {_label(since)}.")
    league, how = narrow(t[t["y"] == y], f, t)
    v = value(league, stat, "team").dropna()
    n = league.groupby("team").size()
    if p["team"] not in v.index:
        _fail(f"The {_nick(p['team'])} have no games like that {_when(y)}.")
    v = v[n[v.index] >= min(MIN_SPLIT, n[p["team"]])]
    order = v.sort_values(ascending=low)
    place = int(v.rank(ascending=low, method="min")[p["team"]])
    name = then(p["team"], _label(y))
    table = pd.DataFrame([{"rank": int(v.rank(ascending=low, method="min")[c]), "team": then(c, _label(y)), "games": int(n[c]), "value": shown(stat, x)} for c, x in order.items()])
    avg = f"The league average is {shown(stat, v.mean())}." if STATS[stat][1] != "margin" else ""
    return {"answer": f"The {name} {_says(stat, v[p['team']], y != YEAR)}{how} {_when(y)}, {_nth(place)} in the league.", "analysis": [x for x in (avg,) if x], "table": table}


def team_rank(conn, p):
    """Which team is best or worst at something: a season, or any season ever."""
    t, stat, f = box(conn), p["stat"], p.get("filters") or {}
    label, _, low, since = STATS[stat]
    asc = low != bool(p.get("worst"))           # low is good and best wanted, or the reverse
    if p.get("most"):                           # "most turnovers", "fewest points": the number itself
        asc = p["most"] == "least"
    then = _then(conn)
    ever = p.get("ever")
    q, how = narrow(t[t["y"] >= since] if ever else t[t["y"] == _season_of(p)], f, t)
    if q.empty:
        _fail(f"There are no games like that {_when(_season_of(p))}.")
    by = ["y", "team"]
    v, n = value(q, stat, by).dropna(), q.groupby(by).size()
    v = v[n[v.index] >= (40 if ever else min(MIN_SPLIT, int(n.max())))].sort_values(ascending=asc)
    rows = [{"rank": i, "team": then(c, _label(y)), **({"season": _label(y)} if ever else {}), "value": shown(stat, x)} for i, ((y, c), x) in enumerate(v.head(30).items(), 1)]
    (y, c), best = v.index[0], v.iloc[0]
    second = f" The {then(v.index[1][1], _label(v.index[1][0]))} are next at {shown(stat, v.iloc[1])}." if not ever else ""
    since_text = [f"Since {_label(since)}, when it was first fully recorded; at least 40 games."] if ever and since > 1946 else ["At least 40 games."] if ever else []
    lead = f"The {_label(y)} {then(c, _label(y))}" if ever else f"The {then(c, _label(y))}"
    tail = f"{how}, the {'lowest' if asc else 'highest'} ever." if ever else f"{how} {_when(y)}, the {'lowest' if asc else 'highest'} in the league."
    return {"answer": f"{lead} {_says(stat, best, ever or y != YEAR)}{tail}", "analysis": since_text + ([second.strip()] if second else []), "table": pd.DataFrame(rows)}


def team_split(conn, p):
    """A record in some situation, for one team or for the best at it."""
    t, f, then = box(conn), p.get("filters") or {}, _then(conn)
    if p.get("ever"):
        q, how = narrow(t, f, t)
        span = ""
    else:
        y = _season_of(p)
        q, how = narrow(t[t["y"] == y], f, t)
        span = f" {_when(y)}"
    if p.get("team"):
        mine = q[q["team_id"] == _id(t, p["team"])] if p.get("ever") else q[q["team"] == p["team"]]
        if mine.empty:
            return {"answer": f"The {_nick(p['team'])} haven't played{how}{span}.", "analysis": [], "table": None}
        w, l = _record(mine)
        table = q.groupby("team")["wl"].agg(w=lambda s: int((s == "W").sum()), l=lambda s: int((s == "L").sum())).reset_index()
        table["pct"] = table["w"] / (table["w"] + table["l"])
        extra = []
        if not p.get("ever"):
            ranked = table[(table["w"] + table["l"]) >= min(MIN_SPLIT, w + l)]
            extra.append(f"That's {_nth(int(ranked['pct'].rank(ascending=False, method='min')[ranked['team'] == p['team']].iloc[0]))} in the league by winning percentage.")
            whole = _record(t[(t["y"] == _season_of(p)) & (t["team"] == p["team"])])
            extra.append(f"They're {whole[0]}-{whole[1]} overall." if _season_of(p) == YEAR else f"They went {whole[0]}-{whole[1]} overall.")
        games = mine.sort_values("date", ascending=False).head(40)
        rows = pd.DataFrame([{"date": r.date.strftime("%Y-%m-%d"), "opponent": f"{'vs' if r.home else 'at'} {r.opp}", "wl": r.wl, "score": f"{int(r.pts)}-{int(r.pts - r.margin)}"} for r in games.itertuples()])
        verb = "are" if not p.get("ever") and _season_of(p) == YEAR else "went" if not p.get("ever") else "are"
        return {"answer": f"The {_nick(p['team'])} {verb} {w}-{l}{how}{span}{' all-time' if p.get('ever') else ''}.", "analysis": extra, "table": rows}
    by = ["y", "team"]
    s = q.assign(won=q["wl"] == "W").groupby(by)["won"].agg(["sum", "size"])
    least = 10 if p.get("ever") else min(MIN_SPLIT, int(s["size"].max()))
    s = s[s["size"] >= least]
    if s.empty:
        _fail(f"No team has enough games{how}{span}.")
    s["pct"], s["l"] = s["sum"] / s["size"], s["size"] - s["sum"]
    s = s.sort_values(["pct", "sum", "l"], ascending=[bool(p.get("worst")), bool(p.get("worst")), not p.get("worst")])
    (y, c), r = s.index[0], s.iloc[0]
    rows = pd.DataFrame([{"rank": i, "team": then(b, _label(a)), **({"season": _label(a)} if p.get("ever") else {}), "w": int(x["sum"]), "l": int(x["l"])} for i, ((a, b), x) in enumerate(s.head(30).iterrows(), 1)])
    return {"answer": f"The {_label(y) + ' ' if p.get('ever') else ''}{then(c, _label(y))} have the {'worst' if p.get('worst') else 'best'} record{how}{span or ' ever'}: {int(r['sum'])}-{int(r['l'])}.",
            "analysis": [f"At least {least} games."], "table": rows}


def team_streak(conn, p):
    """The longest winning or losing streaks, within a season."""
    t, then, kind = box(conn), _then(conn), p.get("result") or "W"
    word = "winning" if kind == "W" else "losing"
    q = t if p.get("ever", True) and not p.get("season") else t[t["y"] == _season_of(p)]
    if p.get("team"):
        q = q[q["team_id"] == _id(t, p["team"])]
    q = q.sort_values(["team_id", "y", "date", "game_id"])
    hit = q["wl"] == kind
    run = (~hit).groupby([q["team_id"], q["y"]]).cumsum()
    s = q[hit].groupby([q["team_id"], q["y"], run]).agg(team=("team", "last"), games=("wl", "size"), start=("date", "min"), end=("date", "max")).reset_index()
    s = s.sort_values(["games", "end"], ascending=[False, False]).head(25)
    if s.empty:
        _fail("No streak like that.")
    b = s.iloc[0]
    rows = pd.DataFrame([{"team": then(r.team, _label(r.y)), "season": _label(r.y), "games": r.games, "from": r.start.strftime("%Y-%m-%d"), "to": r.end.strftime("%Y-%m-%d")} for r in s.itertuples()])
    where = f" {_when(_season_of(p))}" if p.get("season") else "" if p.get("team") else " ever"
    who = f"The {_nick(p['team'])}' longest {word} streak{where} is" if p.get("team") else f"The longest {word} streak{where} is"
    last = "" if p.get("team") else f", by the {then(b.team, _label(b.y))}"
    return {"answer": f"{who} {int(b.games)} games{last}, {b.start.strftime('%b %-d')} to {b.end.strftime('%b %-d, %Y')}.", "analysis": ["Counted within a season, regular season only."], "table": rows}


def team_game(conn, p):
    """Biggest nights: the most or fewest of a stat in a game, or the biggest win or loss."""
    t, then, stat = box(conn), _then(conn), p["stat"]
    label, _, _, since = STATS[stat]
    q = t[t["y"] == _season_of(p)] if p.get("season") else t[t["y"] >= since]
    if p.get("team"):
        q = q[q["team_id"] == _id(t, p["team"])]
    q, how = narrow(q, p.get("filters") or {}, t)
    low = bool(p.get("least"))
    if stat == "margin":
        q = q[q["margin"] > 0] if not low else q[q["margin"] < 0]
    q = q.dropna(subset=[stat]).sort_values([stat, "date"], ascending=[low, False]).head(25)
    if q.empty:
        _fail("No games like that.")
    b, where = q.iloc[0], f" {_when(_season_of(p))}" if p.get("season") else ""
    name, score = then(b["team"], _label(b["y"])), f"{int(b['pts'])}-{int(b['pts'] - b['margin'])}"
    foe, day = then(b["opp"], _label(b["y"])), b["date"].strftime("%b %-d, %Y")
    if stat == "margin":
        size = int(abs(b["margin"]))
        answer = (f"The {_nick(p['team'])}' biggest {'loss' if low else 'win'}{where} was by {size}, {score} against the {foe} on {day}." if p.get("team") else
                  f"The biggest win{where or ' ever'} was by {size}: the {name} beat the {foe} {score} on {day}.")
    else:
        word = "fewest" if low else "most"
        own = f"by the {_nick(p['team'])}" if p.get("team") else "by a team"
        answer = f"The {word} {label} {own} in a game{where or ' ever'} is {int(b[stat])}, {'' if p.get('team') else f'by the {name} '}against the {foe} on {day}."
    rows = pd.DataFrame([{"date": r["date"].strftime("%Y-%m-%d"), "team": then(r["team"], _label(r["y"])), "opponent": then(r["opp"], _label(r["y"])), "wl": r["wl"], "score": f"{int(r['pts'])}-{int(r['pts'] - r['margin'])}",
                          **({} if stat in ("pts", "margin") else {label: int(r[stat])})} for _, r in q.iterrows()])
    # how rare: the share of all team games that reached it, and lately
    rare = []
    if stat not in ("margin",) and not low and not p.get("team"):
        base = t[t["y"] >= since][stat]
        mark = {"pts": 150, "fg3m": 25}.get(stat)
        if mark:
            n, now = int((base >= mark).sum()), int((t[t["y"] == YEAR][stat] >= mark).sum())
            rare = [f"Teams have reached {mark} {n:,} times, {now} of them this season."]
    return {"answer": answer, "analysis": rare + ([f"Since {_label(since)}, when it was first fully recorded."] if since > 1946 and not p.get("season") else []), "table": rows}


def team_rare(conn, p):
    """How often a team reaches a number in a game: this season, by decade, and who did it last."""
    t, then, stat, n = box(conn), _then(conn), p["stat"], p["n"]
    label, _, _, since = STATS[stat]
    q = t[t["y"] >= since].dropna(subset=[stat])
    if p.get("team"):
        q = q[q["team_id"] == _id(t, p["team"])]
    hit = q[q[stat] >= n].sort_values("date", ascending=False)
    who = f"The {_nick(p['team'])}" if p.get("team") else "Teams"
    if hit.empty:
        return {"answer": f"{'The ' + _nick(p['team']) + ' have' if p.get('team') else 'No team has'} never had {n:g} {label} in a game.", "analysis": [f"The most is {int(q[stat].max())}."], "table": None}
    now, games = int((hit["y"] == YEAR).sum()), len(q[q["y"] == YEAR])
    b = hit.iloc[0]
    every = len(q) / len(hit)
    dec = q.assign(d=(q["y"] // 10) * 10, h=q[stat] >= n).groupby("d")["h"].agg(["sum", "size"])
    rows = pd.DataFrame([{"decade": f"{d}s", "games": int(r["sum"]), "team_games": int(r["size"]), "one_in": f"{r['size'] / r['sum']:,.0f}" if r["sum"] else "never"} for d, r in dec.iterrows()])
    return {"answer": f"{who} have had {n:g}+ {label} in a game {len(hit):,} time{'s' if len(hit) != 1 else ''}, about once every {every:,.0f} games.",
            "analysis": [f"It has happened {now} time{'s' if now != 1 else ''} this season, in {games:,} team games.",
                         f"The latest: the {then(b['team'], _label(b['y']))} with {int(b[stat])} against the {then(b['opp'], _label(b['y']))} on {b['date'].strftime('%b %-d, %Y')}."]
                        + ([f"Counted since {_label(since)}, when it was first fully recorded."] if since > 1946 else []), "table": rows}


# ---------------------------------------------------------------- history

def _playoffs(conn):
    """{(year, team): (series won, w, l)}, and each year's finalists."""
    from engine.christmas import finals
    from engine.frames import cached

    def build():
        g = pd.read_sql("SELECT DISTINCT CAST(substr(season_id, 2) AS INTEGER) AS y, game_id, substr(matchup, 1, 3) AS team, substr(matchup, -3) AS opp, wl FROM playoff_games", conn)
        s = g.assign(won=g["wl"] == "W").groupby(["y", "team", "opp"])["won"].agg(["sum", "size"])
        s["series"] = s["sum"] * 2 > s["size"]
        out = s.groupby(["y", "team"]).agg(series=("series", "sum"), w=("sum", "sum"), n=("size", "sum"))
        return {k: (int(r.series), int(r.w), int(r.n - r.w)) for k, r in zip(out.index, out.itertuples())}
    return cached(conn, "playoff_runs", ["playoff_games"], build), {int(s[:4]): v for s, v in finals(conn).items()}


def _titles(conn, t):
    """{franchise id: [years won]} by the year the Finals were played."""
    ids = t.drop_duplicates(["team", "y"]).set_index(["team", "y"])["team_id"]
    out = {}
    for season, team in conn.execute("SELECT season, team FROM champions ORDER BY season"):
        who = ids.get((team, int(season[:4])))
        if who is not None:
            out.setdefault(int(who), []).append(int(season[:4]) + 1)
    return out


def team_history(conn, p):
    t, then, kind = box(conn), _then(conn), p["kind"]
    titles, (runs, finalists) = _titles(conn, t), _playoffs(conn)
    code_now = t.sort_values("date").groupby("team_id")["team"].last()
    if kind == "titles_all":
        rows = sorted(((len(v), v) for v in titles.values()), reverse=True, key=lambda x: (x[0], x[1][-1]))
        by_id = sorted(titles.items(), key=lambda x: (-len(x[1]), -x[1][-1]))
        table = pd.DataFrame([{"team": then(code_now[i], CURRENT_SEASON) if code_now[i] in TEAMS else code_now[i], "titles": len(v), "last": v[-1], "years": ", ".join(map(str, v[::-1][:8])) + (" and earlier" if len(v) > 8 else "")} for i, v in by_id])
        a, b = by_id[0], by_id[1]
        return {"answer": f"The {_nick(code_now[a[0]])} have the most championships with {len(a[1])}, then the {_nick(code_now[b[0]])} with {len(b[1])}.",
                "analysis": ["A franchise keeps the titles it won under other names and in other cities."], "table": table}
    who, name = _id(t, p["team"]), _nick(p["team"])
    codes = {(r.y, r.team) for r in t[t["team_id"] == who].drop_duplicates(["y", "team"])[["y", "team"]].itertuples()}
    been = sorted(k for k in runs if k in codes)
    if kind == "titles":
        v = titles.get(who, [])
        if not v:
            made = [y + 1 for y, c in been if c in finalists.get(y, ())]
            return {"answer": f"The {name} have never won an NBA championship.", "analysis": [f"They've played in {len(made)} Finals, last in {made[-1]}." if made else "They've never reached the Finals."], "table": None}
        rows = pd.DataFrame([{"year": y, "team": then(c, _label(y - 1)), "beat": then(finalists[y - 1][1], _label(y - 1)) if y - 1 in finalists else "", "record": "-".join(map(str, _record(t[(t["y"] == y - 1) & (t["team"] == c)])))}
                             for y in v[::-1] for c in [next(c for a, c in codes if a == y - 1)]])
        return {"answer": f"The {name} have won {len(v)} championship{'s' if len(v) != 1 else ''}, the last in {v[-1]}.", "analysis": [], "table": rows}
    if kind == "last_finals":
        made = [(y, c) for y, c in been if c in finalists.get(y, ())]
        if not made:
            return {"answer": f"The {name} have never been to the Finals.", "analysis": [], "table": None}
        y, c = made[-1]
        won = finalists[y][0] == c
        rows = pd.DataFrame([{"year": a + 1, "team": then(b, _label(a)), "opponent": then(finalists[a][1] if finalists[a][0] == b else finalists[a][0], _label(a)), "result": "Won" if finalists[a][0] == b else "Lost"} for a, b in made[::-1]])
        return {"answer": f"The {name} last made the Finals in {y + 1} and {'won' if won else 'lost'} to the {then(finalists[y][0], _label(y))}.".replace(f"and won to the {then(finalists[y][0], _label(y))}", "and won it"),
                "analysis": [f"They've been to {len(made)}, and won {len(titles.get(who, []))}."], "table": rows}
    if kind in ("last_playoffs", "playoffs"):
        been = [k for k in been if (p.get("from") or 0) <= k[0] + 1 <= (p.get("to") or 9999)]
        if not been:
            return {"answer": f"The {name} have never made the playoffs." if not (p.get("from") or p.get("to")) else f"The {name} haven't made the playoffs{_in_years(p)}.", "analysis": [], "table": None}
        w, l = sum(runs[k][1] for k in been), sum(runs[k][2] for k in been)
        final = lambda y, c: "Won the title" if finalists.get(y, ("",))[0] == c else "Lost in the Finals" if c in finalists.get(y, ()) else f"Won {runs[(y, c)][0]} series" if runs[(y, c)][0] else "Lost first series"
        rows = pd.DataFrame([{"year": y + 1, "team": then(c, _label(y)), "w": runs[(y, c)][1], "l": runs[(y, c)][2], "result": final(y, c)} for y, c in been[::-1]])
        y, c = been[-1]
        if kind == "last_playoffs":
            return {"answer": f"The {name} last made the playoffs in {y + 1}, going {runs[(y, c)][1]}-{runs[(y, c)][2]}.", "analysis": [f"{final(y, c)} that year." if not final(y, c).startswith("Lost first") else "They lost their first series."], "table": rows}
        return {"answer": f"The {name} are {w}-{l} in the playoffs{_in_years(p) if p.get('from') or p.get('to') else ' all-time'}, in {len(been)} trip{'s' if len(been) != 1 else ''}.", "analysis": [f"They last made it in {y + 1}."], "table": rows}
    # best and worst seasons
    s = t[t["team_id"] == who].assign(won=lambda d: d["wl"] == "W").groupby(["y", "team"]).agg(w=("won", "sum"), n=("won", "size"), margin=("margin", "mean"))
    s = s[(s["n"] >= 40)]
    s["pct"] = s["w"] / s["n"]
    s = s.sort_values(["pct", "margin"], ascending=kind == "worst_season")
    (y, c), r = s.index[0], s.iloc[0]
    rows = pd.DataFrame([{"season": _label(a), "team": then(b, _label(a)), "w": int(x["w"]), "l": int(x["n"] - x["w"]), "margin": round(float(x["margin"]), 1),
                          "playoffs": "Won the title" if finalists.get(a, ("",))[0] == b else "Lost in the Finals" if b in finalists.get(a, ()) else f"Won {runs[(a, b)][0]} series" if (a, b) in runs and runs[(a, b)][0] else "Lost first series" if (a, b) in runs else "Missed"} for (a, b), x in s.head(25).iterrows()])
    return {"answer": f"The {name}' {'worst' if kind == 'worst_season' else 'best'} season was {_label(y)}: {int(r['w'])}-{int(r['n'] - r['w'])}, with an average margin of {r['margin']:+.1f}.", "analysis": [], "table": rows}


def _short(team):
    return "Trail Blazers" if team.endswith("Trail Blazers") else team.split()[-1]


def _in_years(p):
    a, b = p.get("from"), p.get("to")
    if a == 2001 and not b:
        return " in the 21st century"
    if a and b:
        return f" in the {a}s" if a % 10 == 0 and b == a + 9 else f" from {a} to {b}"
    return f" since {a}" if a else f" through {b}" if b else " ever"


def playoff_runs(conn, p):
    """Champions by losses or record on the way to the title, or one team's one run."""
    t, then = box(conn), _then(conn)
    runs, finalists = _playoffs(conn)
    if p["kind"] == "one":
        y = int(p["season"][:4])
        code = next((c for c in t[(t["y"] == y) & (t["team_id"] == _id(t, p["team"]))]["team"].unique()), None)
        if (y, code) not in runs:
            return _fail(f"The {_nick(p['team'])} weren't in the {y + 1} playoffs.")
        series, w, l = runs[(y, code)]
        end = finalists.get(y)
        said = "They won the title." if end and end[0] == code else "They lost in the Finals." if end and code in end else f"They won {series} series." if series else "They lost their first series."
        return {"answer": f"The {then(code, _label(y))} went {w}-{l} in the {y + 1} playoffs.", "analysis": [said], "table": None}
    a, b = p.get("from") or 0, p.get("to") or 9999
    rows = [{"year": y + 1, "team": then(f[0], _label(y)), "w": runs[(y, f[0])][1], "l": runs[(y, f[0])][2], "beat": then(f[1], _label(y))}
            for y, f in finalists.items() if a <= y + 1 <= b and (y, f[0]) in runs]
    if not rows:
        return _fail("There are no playoffs in those years.")
    pct = lambda r: r["w"] / (r["w"] + r["l"])
    kind = p["kind"]
    order = {"fewest": lambda r: (r["l"], -r["w"], -r["year"]), "most": lambda r: (-r["l"], pct(r), -r["year"]),
             "best": lambda r: (-pct(r), -r["w"], -r["year"]), "worst": lambda r: (pct(r), -r["year"])}[kind]
    rows.sort(key=order)
    top, when = rows[0], _in_years(p)
    same = [r for r in rows if (r["l"] == top["l"] if kind in ("fewest", "most") else pct(r) == pct(top))]
    names = [f"the {r['year']} {_short(r['team'])}" for r in same]
    who = ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else names[0]
    if len(names) > 4:
        who = f"{len(names)} champions, most recently {max(same, key=lambda r: r['year'])['year']}'s {_short(max(same, key=lambda r: r['year'])['team'])},"
    who = who[0].upper() + who[1:]
    if kind in ("fewest", "most"):
        n = {1: "once", 2: "twice"}.get(top["l"], f"{top['l']} times")
        answer = f"{who}{' each' if len(same) > 1 else ''} lost {'just ' if top['l'] == 1 else ''}{n} on the way to the title, the {kind} by a champion{when}."
    elif len(same) == 1:
        answer = f"{who} went {top['w']}-{top['l']} on the way to the title, the {kind} playoff record by a champion{when}."
    else:
        answer = f"{who} share the {kind} playoff record by a champion{when}."
    return {"answer": answer, "analysis": ["Only champions are counted. Every other team ends by losing a series."], "table": pd.DataFrame(rows[:25])}


CAREER = ["pts", "reb", "ast", "stl", "blk", "fg3m", "oreb", "dreb", "ftm", "fgm"]


def _totals(conn, t):
    """Every player's totals with every franchise, under all its names. One read, kept."""
    from engine.frames import cached

    def build():
        q = pd.read_sql(f"SELECT player_id, player_name AS player, CAST(substr(season_id, 2) AS INTEGER) AS y, substr(matchup, 1, 3) AS team, COUNT(*) AS games, "
                        f"{', '.join(f'SUM({k}) AS {k}' for k in CAREER)} FROM games GROUP BY player_id, season_id, team", conn)
        # the oldest box scores are missing assists and rebounds (Bob Cousy's, Bob
        # Pettit's); the official season totals aren't. They're one line a season, so
        # only where he spent it all with one team
        try:
            s = pd.read_sql(f"SELECT player_id, CAST(substr(season, 1, 4) AS INTEGER) AS y, gp, {', '.join(CAREER)} FROM season_totals_all", conn).drop_duplicates(["player_id", "y"])
            whole = q.groupby(["player_id", "y"])["team"].transform("size") == 1
            m = q[["player_id", "y"]].merge(s, on=["player_id", "y"], how="left")
            for k in CAREER:
                better = whole.to_numpy() & (m[k].to_numpy(float) > q[k].fillna(0).to_numpy(float))
                q.loc[better, k] = m[k].to_numpy(float)[better]
        except pd.errors.DatabaseError:
            pass
        q = q.merge(t[["y", "team", "team_id"]].drop_duplicates(), on=["y", "team"])
        by = q.groupby(["team_id", "player_id"])
        return by[["games", *CAREER]].sum().assign(player=by["player"].last(), first=by["y"].min(), last=by["y"].max()).reset_index()
    return cached(conn, "franchise_totals", ["games", "team_games", "season_totals_all"], build)


def franchise_leaders(conn, p):
    """A franchise's own all-time leaders, under every name it has had."""
    t, stat = box(conn), p["stat"]
    who = _id(t, p["team"])
    codes = t[t["team_id"] == who].groupby("team")["y"].agg(["min", "max"])
    q = _totals(conn, t)
    q = q[q["team_id"] == who].sort_values(stat, ascending=False).head(25)
    rows = [(r.player_id, r.player, r.games, getattr(r, stat), f"2{r.first}", f"2{r.last}") for r in q.itertuples()]
    if not rows:
        _fail("No players found for that team.")
    label = "games" if stat == "games" else STATS[stat][0]
    span = lambda a, b: f"{str(a)[1:]}-{str(int(str(b)[1:]) + 1)}"
    table = pd.DataFrame([{"rank": i, "player": n, "games": g, **({} if stat == "games" else {stat: int(v or 0)}), "years": span(a, b)} for i, (_, n, g, v, a, b) in enumerate(rows, 1)])
    now = [r[1] for r in rows if str(r[5]) == f"2{YEAR}"]
    since = 0 if stat == "games" else STATS[stat][3]
    first = int(codes["min"].min())
    verb = {"games": "has played the most games for", "pts": "is the all-time leading scorer for"}.get(stat, f"has the most {label} for")
    return {"answer": f"{rows[0][1]} {verb} the {_nick(p['team'])}, with {int(rows[0][3]):,}{'' if stat == 'games' else ' ' + label}.",
            "analysis": [x for x in (f"{now[0]} is the highest still with the team." if now and now[0] != rows[0][1] else "", f"{label.capitalize()} weren't kept for every game before {_label(1951 if stat in ('reb', 'ast') else since)}." if since > first else "") if x], "table": table}


def summary(conn, team):
    """What a team's page shows from here: its numbers and ranks, its record in each
    situation, its own records, and its all-time leaders."""
    t, then = box(conn), _then(conn)
    who, now = _id(t, team), t[t["y"] == YEAR]
    numbers = []
    for name, stat in (("Offense, per 100 possessions", "ortg"), ("Defense, per 100 possessions", "drtg"), ("Possessions a game", "pace"), ("Three-point accuracy", "fg3_pct"), ("Threes made", "fg3m"),
                       ("Opponents' three-point accuracy", "opp_fg3_pct"), ("Shooting, threes counted extra", "efg_pct"), ("Rebounds", "reb"), ("Assists", "ast"), ("Turnovers", "tov")):
        v = value(now, stat, "team")
        numbers.append({"name": name, "stat": stat, "value": shown(stat, v[team]), "rank": int(v.rank(ascending=STATS[stat][2], method="min")[team])})
    splits, mine = [], now[now["team"] == team]
    for name, f in (("Against winning teams", {"quality": "winning"}), ("Against losing teams", {"quality": "losing"}), ("Against the East", {"conference": "east"}), ("Against the West", {"conference": "west"}),
                    ("Decided by 5 or less", {"close": True}), ("In overtime", {"overtime": True}), ("On back-to-backs", {"back_to_back": True})):
        w, l = _record(narrow(mine, f, t)[0])
        splits.append({"name": name, "value": f"{w}-{l}"})
    own, records = t[t["team_id"] == who], []
    s = own.assign(won=own["wl"] == "W").groupby(["y", "team"])["won"].agg(["sum", "size"])
    s = s[s["size"] >= 40]
    y, c = (s["sum"] / s["size"]).idxmax()
    records.append({"name": "Best season", "value": f"{int(s.loc[(y, c), 'sum'])}-{int(s.loc[(y, c), 'size'] - s.loc[(y, c), 'sum'])}", "text": f"{_label(y)}{'' if c == team else ', as the ' + then(c, _label(y))}"})
    r = team_streak(conn, {"team": team, "ever": True})["table"].iloc[0]
    records.append({"name": "Longest winning streak", "value": f"{int(r['games'])} games", "text": r["season"]})
    for name, stat in (("Most points", "pts"), ("Most threes", "fg3m"), ("Biggest win", "margin")):
        q = own[own["y"] >= STATS[stat][3]].dropna(subset=[stat])
        b = q.loc[q[stat].idxmax()]
        records.append({"name": name, "value": f"by {int(b[stat])}" if stat == "margin" else str(int(b[stat])), "text": f"against the {then(b['opp'], _label(b['y']))}, {b['date'].strftime('%b %-d, %Y')}"})
    q, leaders = _totals(conn, t), []
    q = q[q["team_id"] == who]
    for name, stat in (("Points", "pts"), ("Rebounds", "reb"), ("Assists", "ast"), ("Steals", "stl"), ("Blocks", "blk"), ("Threes", "fg3m"), ("Games", "games")):
        b = q.loc[q[stat].idxmax()]
        leaders.append({"name": name, "id": int(b["player_id"]), "player": b["player"], "value": f"{int(b[stat]):,}"})
    return {"numbers": numbers, "splits": splits, "records": records, "leaders": leaders}


# ---------------------------------------------------------------- now

def roster(conn, p):
    from engine import pages
    b = pages.team(conn, p["team"])
    if not b:
        _fail("That team isn't in this season's games.")
    ages = dict(conn.execute("SELECT player_id, birthdate FROM player_bio WHERE birthdate IS NOT NULL").fetchall())
    rows = pd.DataFrame([{"player": r["name"], "age": int((pd.Timestamp.now() - pd.Timestamp(ages[r["id"]])).days / 365.25) if r["id"] in ages else None, "gp": r["gp"], "mpg": r["mpg"],
                          "pts": r["pts"], "reb": r["reb"], "ast": r["ast"], "status": "Out" if r["out"] else ""} for r in b["roster"]])
    top = sorted(b["roster"], key=lambda r: -r["pts"])[0]
    return {"answer": f"{top['name']} leads the {_nick(p['team'])} roster with {top['pts']:.1f} points a game.", "analysis": ["Players with at least three games for them this season, by minutes."], "table": rows}


def last_game(conn, p):
    """A team's last game, or every score from the league's last night."""
    t, then = box(conn), _then(conn)
    now = t[t["y"] == YEAR]
    if p.get("team"):
        q = now[now["team"] == p["team"]].sort_values("date")
        if q.empty:
            _fail(f"The {_nick(p['team'])} haven't played yet this season.")
        r = q.iloc[-1]
        lines = pd.read_sql("SELECT player_name AS player, substr(matchup, 1, 3) AS team, min, pts, reb, ast, stl, blk, fgm, fga, fg3m, fg3a, tov, plus_minus FROM games WHERE game_id = ? ORDER BY substr(matchup, 1, 3) != ?, min DESC",
                            conn, params=[r["game_id"], p["team"]])
        top = lines[lines["team"] == p["team"]].sort_values("pts", ascending=False).iloc[0] if len(lines) else None
        return {"answer": f"The {_nick(p['team'])} {'beat' if r['wl'] == 'W' else 'lost to'} the {_nick(r['opp'])} {int(max(r['pts'], r['pts'] - r['margin']))}-{int(min(r['pts'], r['pts'] - r['margin']))} on {r['date'].strftime('%b %-d')}.",
                "analysis": [f"{top['player']} led them with {int(top['pts'])} points."] if top is not None else [], "table": lines, "data": {"box": r["game_id"]}}
    day = now["date"].max()
    q = now[(now["date"] == day) & (now["wl"] == "W")]
    rows = pd.DataFrame([{"winner": then(r.team, CURRENT_SEASON), "loser": then(r.opp, CURRENT_SEASON), "score": f"{int(r.pts)}-{int(r.pts - r.margin)}"} for r in q.itertuples()])
    first = "; ".join(f"{a} {s} over the {b}" for a, b, s in rows.head(2).itertuples(index=False))
    return {"answer": f"There were {len(rows)} games on {day.strftime('%b %-d')}, the last night in our data." if len(rows) != 1 else f"The {rows.iloc[0]['winner']} beat the {rows.iloc[0]['loser']} {rows.iloc[0]['score']} on {day.strftime('%b %-d')}, the only game.",
            "analysis": [f"Among them: {first}."] if len(rows) > 1 else [], "table": rows}


def ages(conn, p):
    """The youngest and oldest teams (by minutes) or players this season."""
    g = pd.read_sql("SELECT player_id, player_name AS player, substr(matchup, 1, 3) AS team, SUM(min) AS min, COUNT(*) AS gp FROM games WHERE season_id = ? GROUP BY player_id, team", conn, params=[f"2{YEAR}"])
    born = dict(conn.execute("SELECT player_id, birthdate FROM player_bio WHERE birthdate IS NOT NULL").fetchall())
    g = g[g["player_id"].isin(born)]
    g["age"] = [(pd.Timestamp.now() - pd.Timestamp(born[i])).days / 365.25 for i in g["player_id"]]
    old = p.get("oldest")
    if p["who"] == "player":
        s = g.sort_values("age", ascending=not old).drop_duplicates("player_id").head(25)
        b = s.iloc[0]
        return {"answer": f"{b['player']} is the {'oldest' if old else 'youngest'} player to appear this season, at {int(b['age'])}.", "analysis": [],
                "table": pd.DataFrame([{"player": r.player, "team": r.team, "age": int(r.age), "gp": r.gp} for r in s.itertuples()])}
    s = (g["age"] * g["min"]).groupby(g["team"]).sum() / g.groupby("team")["min"].sum()
    s = s.sort_values(ascending=not old)
    table = pd.DataFrame([{"rank": i, "team": _nick(c), "average_age": round(float(v), 1)} for i, (c, v) in enumerate(s.items(), 1)])
    if p.get("team"):
        i = list(s.index).index(p["team"]) + 1
        return {"answer": f"The {_nick(p['team'])} average {s[p['team']]:.1f} years old, {_nth(i)}-{'oldest' if old else 'youngest'} in the league.".replace("1st-", ""), "analysis": ["Weighted by minutes played."], "table": table}
    return {"answer": f"The {_nick(s.index[0])} are the {'oldest' if old else 'youngest'} team this season, averaging {s.iloc[0]:.1f} years old.", "analysis": ["Weighted by minutes played."], "table": table}


# ---------------------------------------------------------------- players, from the same tables

def player_record(conn, p):
    """The most of a stat by a player in one game: ever, in a season, in the playoffs, for a team."""
    stat, po = p["stat"], p.get("playoffs")
    where, args = [f"{stat} IS NOT NULL"], []
    if p.get("season"):
        where.append("season_id = ?")
        args.append(f"{4 if po else 2}{p['season'][:4]}")
    if p.get("team"):
        where.append("substr(matchup, 1, 3) = ?")
        args.append(p["team"])
    q = pd.read_sql(f"SELECT player_name AS player, game_date, matchup, wl, min, pts, reb, ast, stl, blk, fg3m, season_id FROM {'playoff_games' if po else 'games'} WHERE {' AND '.join(where)} ORDER BY {stat} DESC LIMIT 25", conn, params=args)
    if q.empty:
        _fail("No games like that in the data.")
    q["date"] = pd.to_datetime(q["game_date"], format="mixed").dt.strftime("%Y-%m-%d")
    b, label = q.iloc[0], STATS[stat][0]
    tied = [n for n in dict.fromkeys(q[q[stat] == b[stat]]["player"])]
    own = f" for the {_nick(p['team'])}" if p.get("team") else ""
    where_text = f"{' in the playoffs' if po else ''}{own}{' this season' if p.get('season') == CURRENT_SEASON else ' in ' + p['season'] if p.get('season') else ''}"
    then = _then(conn)
    y = _label(int(str(b["season_id"])[1:]))
    first = STATS[stat][3]
    noted = [f"{label.capitalize()} weren't kept for every game before {_label(first)}."] if first > 1946 and not p.get("season") else []
    lead = (f"{b['player']} has the most {label} in a game{where_text}: {int(b[stat])}, {'at' if '@' in b['matchup'] else 'vs'} the {then(b['matchup'][-3:], y)} on {pd.Timestamp(b['date']).strftime('%b %-d, %Y')}." if len(tied) == 1 else
            f"{' and '.join(tied[:2]) if len(tied) == 2 else f'{len(tied)} players'} share the most {label} in a game{where_text}: {int(b[stat])}.")
    return {"answer": lead, "analysis": noted, "table": q[["player", "date", "matchup", "wl", *dict.fromkeys([stat, "pts", "reb", "ast"])]]}


def game_search(conn, p):
    """Games with at least some numbers and none of another: "30 points and 0 turnovers"."""
    where, args, text = [], [], []
    for k, v in p["conditions"].items():
        where.append(f"{k} >= ?")
        args.append(v)
        text.append(f"{v:g}+ {STATS[k][0]}")
    for k in p["none"]:
        where.append(f"{k} = 0")
        text.append(f"no {STATS[k][0]}")
    first = max([STATS[k][3] for k in p["none"]] + [1946])
    where.append("season_id >= ?")
    args.append(f"2{first}")
    if p.get("season"):
        where.append("season_id = ?")
        args.append(f"2{p['season'][:4]}")
    if p.get("player"):
        where.append("player_name = ?")
        args.append(p["player"])
    if p.get("team"):
        where.append("substr(matchup, 1, 3) = ?")
        args.append(p["team"])
    lead = next(iter(p["conditions"]))
    q = pd.read_sql(f"SELECT player_name AS player, game_date, matchup, wl, min, pts, reb, ast, stl, blk, fg3m, tov FROM games WHERE {' AND '.join(where)} ORDER BY {lead} DESC", conn, params=args)
    line, when = " and ".join(text), " this season" if p.get("season") == CURRENT_SEASON else f" in {p['season']}" if p.get("season") else f" since {_label(first)}" if first > 1946 else " ever"
    if q.empty:
        return {"answer": f"{p.get('player') or 'Nobody'} {'has no' if p.get('player') else 'has a'} game with {line}{when}.", "analysis": [], "table": None}
    q["date"] = pd.to_datetime(q["game_date"], format="mixed").dt.strftime("%Y-%m-%d")
    names, b = q["player"].value_counts(), q.iloc[0]
    n = len(q)
    if p.get("player"):
        answer = f"{p['player']} has {n:,} game{'s' if n != 1 else ''} with {line}{when}."
    else:
        answer = f"There {'have' if n != 1 else 'has'} been {n:,} game{'s' if n != 1 else ''} with {line}{when}, the biggest {int(b[lead])} by {b['player']}."
    most = [f"{names.index[0]} has the most, with {names.iloc[0]}."] if not p.get("player") and names.iloc[0] > 1 and (len(names) == 1 or names.iloc[0] > names.iloc[1]) else []
    return {"answer": answer, "analysis": most, "table": q[["player", "date", "matchup", "wl", *dict.fromkeys([lead, "pts", "reb", "ast", *p["none"]])]].head(50)}


def playoff_averages(conn, p):
    """A player's playoff averages: his career, a season's run, or only the Finals."""
    q = pd.read_sql("SELECT CAST(substr(season_id, 2) AS INTEGER) AS y, matchup, wl, min, pts, reb, ast, stl, blk, tov, fgm, fga, fg3m, fg3a, ftm, fta FROM playoff_games WHERE player_name = ?", conn, params=[p["player"]])
    where = " in the playoffs"
    if p.get("finals"):
        _, finalists = _playoffs(conn)
        q = q[[{m[:3], m[-3:]} == set(finalists.get(y, ())) for y, m in zip(q["y"], q["matchup"])]]
        where = " in the Finals"
    if p.get("season"):
        q = q[q["y"] == int(p["season"][:4])]
        where = f" in the {int(p['season'][:4]) + 1} {'Finals' if p.get('finals') else 'playoffs'}"
    if p.get("opponent"):
        q = q[q["matchup"].str[-3:] == p["opponent"]]
        where += f" against the {_nick(p['opponent'])}"
    if q.empty:
        return {"answer": f"{p['player']} hasn't played{where}.", "analysis": [], "table": None}
    line = lambda d: {"pts": d["pts"].mean(), "reb": d["reb"].mean(), "ast": d["ast"].mean(), "stl": d["stl"].mean(), "blk": d["blk"].mean(), "fg3m": d["fg3m"].mean(), "tov": d["tov"].mean()}
    a, want = line(q), [k for k in p.get("stats") or [] if k in ("pts", "reb", "ast", "stl", "blk", "fg3m", "tov")] or ["pts", "reb", "ast"]
    names = {"pts": "PPG", "reb": "RPG", "ast": "APG", "stl": "SPG", "blk": "BPG", "fg3m": "3PM", "tov": "turnovers"}
    said = [f"{a[k]:.1f} {names[k]}" for k in want if a[k] == a[k]]
    w, l = _record(q)
    rows = pd.DataFrame([{"season": _label(y), "team": "/".join(dict.fromkeys(d["matchup"].str[:3])), "gp": len(d), "w": _record(d)[0], "l": _record(d)[1], **{k: round(float(v), 1) for k, v in list(line(d).items())[:5] if v == v},
                          "fg_pct": round(float(d["fgm"].sum() / max(d["fga"].sum(), 1)), 3)} for y, d in sorted(q.groupby("y"), reverse=True)])
    joined = said[0] if len(said) == 1 else ", ".join(said[:-1]) + " and " + said[-1]
    active = conn.execute("SELECT 1 FROM games WHERE player_name = ? AND season_id = ? LIMIT 1", (p["player"], f"2{YEAR}")).fetchone()
    career = "" if p.get("season") else " in his career"
    return {"answer": f"{p['player']} {'has averaged' if active and not p.get('season') else 'averaged'} {joined}{where}{career}.", "analysis": [f"That's {len(q)} games, and his teams went {w}-{l}."], "table": rows}


def playoff_leaders(conn, p):
    """The most of a stat in playoff games, career."""
    stat = p["stat"]
    q = pd.read_sql(f"SELECT player_name AS player, COUNT(*) AS games, SUM({stat}) AS total FROM playoff_games GROUP BY player_id ORDER BY total DESC LIMIT 25", conn)
    q["total"] = q["total"].astype(int)
    q.insert(0, "rank", range(1, len(q) + 1))
    a, b = q.iloc[0], q.iloc[1]
    first = STATS[stat][3]
    return {"answer": f"{a['player']} has the most playoff {STATS[stat][0]} ever with {a['total']:,}, ahead of {b['player']} with {b['total']:,}.",
            "analysis": [f"{STATS[stat][0].capitalize()} weren't kept for every game before {_label(first)}."] if first > 1950 else [], "table": q}
