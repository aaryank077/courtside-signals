"""A page for every team, and for every star player.

    team(conn, code, extras)     this season, form, schedule, roster, who's hurt, recent years, titles
    player(conn, id, extras)     this season and where it ranks, honors, career, highs, last games

`extras` is what the daily models already worked out (power rankings, award
points, season wins) and the questions to ask next. A star is anyone who has
made an All-Star or All-NBA team, or scores STAR_PPG this season.
"""

import re

import pandas as pd

from engine.vocab import CURRENT_SEASON, TEAMS

STAR_PPG = 18
YEAR = int(CURRENT_SEASON[:4])
SID = f"2{YEAR}"
LINE = (("pts", "Points"), ("reb", "Rebounds"), ("ast", "Assists"), ("stl", "Steals"), ("blk", "Blocks"), ("fg3m", "Threes"))


def _label(year):
    return f"{year}-{str(year + 1)[-2:]}"


def _ratio(a, b, digits=3):
    return round(float(a) / float(b), digits) if b else None


def _mean(x, digits=1):
    return round(float(x.mean()), digits) if len(x) else None


def index(conn):
    """{teams: [[code, name]], stars: [[id, name, team or null]]}: who has a page.
    This season's stars come first, by scoring, then the greats by career points."""
    from engine import champions
    names = champions.team_names(conn)
    now = conn.execute("SELECT player_id, player_name, substr(matchup, 1, 3), AVG(pts), COUNT(*) FROM games WHERE season_id = ? GROUP BY player_id", (SID,)).fetchall()
    # the team of his latest game, not of an arbitrary one
    latest = _latest_teams(conn)
    decorated = {int(p) for p, in conn.execute("SELECT DISTINCT player_id FROM player_awards WHERE award IN ('all_star', 'all_nba')")}
    stars = [(ppg, pid, n) for pid, n, _, ppg, gp in now if pid in decorated or (ppg >= STAR_PPG and gp >= 8)]
    here = {pid for _, pid, _ in stars}
    past = conn.execute("SELECT player_id, player_name, pts FROM career_totals WHERE pts IS NOT NULL ORDER BY pts DESC").fetchall()
    return {"teams": sorted(([t, champions.team_name(names, t, CURRENT_SEASON)] for t in TEAMS), key=lambda x: x[1]),
            "stars": [[pid, n, latest.get(pid)] for _, pid, n in sorted(stars, reverse=True)] + [[pid, n, None] for pid, n, _ in past if pid in decorated and pid not in here]}


def named(question):
    """{"kind", "id"} when the question is only a team's or a player's name
    ("atlanta hawks", "jokic"), else None: then there's nothing to work out, and
    the page is the answer."""
    from engine import roster
    from engine.parser import _find_players, normalize
    text = re.sub(r"^the ", "", normalize(question).strip(" ?.!"))
    players, found, covered = _find_players(text)
    if not text or any(c != " " and i not in covered for i, c in enumerate(text)):
        return None
    if len(players) == 1 and not found:
        ids = [p["id"] for p in sorted(roster.get_players(), key=lambda p: not p["is_active"]) if p["full_name"] == players[0]]
        return {"kind": "player", "id": ids[0]} if ids else None
    # "atlanta hawks" is the team twice, by city and by name
    if not players and len({(f["kind"], f["value"]) for f in found}) == 1 and found[0]["kind"] == "team":
        return {"kind": "team", "id": found[0]["value"]}
    return None


def slug(name):
    """"Nikola Jokić" -> "nikola-jokic", "Philadelphia 76ers" -> "76ers"."""
    from engine.parser import normalize
    return re.sub(r"[^a-z0-9]+", "-", normalize(name).replace("'", "").replace(".", "")).strip("-")


def _teams():
    from engine.next_questions import nick
    return {slug(nick(t)): t for t in TEAMS}


_slugs = {}             # the last index's addresses


def _players(known):
    """{slug: id}. A name two players share goes to the one with a page, then the
    active one; the other keeps his number for an address."""
    from engine import roster
    if _slugs.get("known") is known and _slugs.get("out"):
        return _slugs["out"]
    stars = [(int(i), n) for i, n, _ in (known or {}).get("stars", [])]
    out = {}
    for i, n in stars + ([(int(p["id"]), p["full_name"]) for p in sorted(roster.get_players(), key=lambda p: not p["is_active"])] if known is not None else []):
        out.setdefault(slug(n), i)
    _slugs.update(known=known, out=out)
    return out


def find(kind, text, known=None):
    """What an address names, as a team code or a player id (both as text): "celtics", "BOS",
    "victor-wembanyama" or "1641705". known: this database's index()."""
    text = text.strip()
    if kind == "team":
        return text.upper() if text.upper() in TEAMS else _teams().get(slug(text), text.upper())
    return text if text.isdigit() else str(_players(known).get(slug(text), ""))


def address(kind, key, known=None):
    """The readable half of a page's address, the reverse of find()."""
    if kind == "team":
        return next((s for s, t in _teams().items() if t == key), key)
    return next((s for s, i in _players(known).items() if str(i) == str(key)), str(key))


def _latest_teams(conn):
    g = pd.read_sql("SELECT player_id, game_date, substr(matchup, 1, 3) AS team FROM games WHERE season_id = ?", conn, params=[SID])
    g["date"] = pd.to_datetime(g["game_date"], format="%b %d, %Y")
    return {int(p): t for p, t in g.sort_values("date").drop_duplicates("player_id", keep="last")[["player_id", "team"]].itertuples(index=False)}


def _hurt(conn):
    from engine.advanced import key
    try:
        return {key(p): {"status": s, "returns": r, "part": part} for p, s, r, part in conn.execute("SELECT player, status, returns, part FROM injury_report")}
    except Exception:
        return {}


# ---------------------------------------------------------------- a team

ROUNDS = ["Lost in the first round", "Lost in the second round", "Lost in the conference finals", "Lost in the Finals", "Won the title"]


def _years(conn, team_id, n=10):
    """The franchise's last n finished seasons: [{season, w, l, result}], newest first."""
    rows = conn.execute("SELECT season, team, SUM(wl = 'W'), SUM(wl = 'L') FROM team_games WHERE team_id = ? AND season < ? GROUP BY season ORDER BY season DESC LIMIT ?",
                        (team_id, CURRENT_SEASON, n)).fetchall()
    won = dict(conn.execute("SELECT season, team FROM champions").fetchall())
    out = []
    for season, team, w, l in rows:
        po = conn.execute("SELECT substr(matchup, -3), SUM(wl = 'W'), COUNT(*) FROM (SELECT DISTINCT game_id, matchup, wl FROM playoff_games WHERE season_id = ? AND substr(matchup, 1, 3) = ?) GROUP BY 1",
                          (f"4{season[:4]}", team)).fetchall()
        series = sum(a * 2 > b for _, a, b in po)
        result = "Won the title" if won.get(season) == team else ROUNDS[min(series, 3)] if po else "Missed the playoffs"
        out.append({"season": season, "w": int(w), "l": int(l), "result": result})
    return out


def team(conn, code, extras=None):
    from engine import champions, leaders, team_facts
    from engine.advanced import key
    if code not in TEAMS:
        return None
    x = extras or {}
    table = leaders.standings(conn)
    conf, row = next(((c, r) for c in ("east", "west") for r in table.get(c, []) if r["team"] == code), (None, None))
    if not row:
        return None
    g = pd.read_sql("SELECT season, game_id, game_date, team, team_id, matchup, wl, pts, plus_minus AS margin FROM team_games WHERE season = ? AND wl IS NOT NULL", conn, params=[CURRENT_SEASON])
    mine = g[g["team"] == code].sort_values("game_date")
    team_id = int(mine["team_id"].iloc[0])
    allowed = g.assign(allowed=g["pts"] - g["margin"]).groupby("team")
    scoring, defense = g.groupby("team")["pts"].mean(), allowed["allowed"].mean()
    rank = lambda s, low=False: int(s.rank(ascending=low, method="min")[code])
    rec = lambda q: f"{int((q['wl'] == 'W').sum())}-{int((q['wl'] == 'L').sum())}"
    home, close = ~mine["matchup"].str.contains("@"), mine["margin"].abs() <= 5
    names, nick = champions.team_names(conn), lambda t: champions.team_name(names, t, CURRENT_SEASON)
    day = lambda d: pd.Timestamp(d).strftime("%b %-d")
    results = [{"date": day(r.game_date), "opp": r.matchup[-3:], "home": "@" not in r.matchup, "won": r.wl == "W", "score": f"{int(r.pts)}-{int(r.pts - r.margin)}", "id": r.game_id}
               for r in mine.tail(5).iloc[::-1].itertuples()]
    games = conn.execute("SELECT date_est, start_utc, home, away, game_id FROM schedule WHERE (home = ? OR away = ?) AND status < 3 AND date_est >= ? ORDER BY start_utc LIMIT 5",
                         (code, code, pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d"))).fetchall()
    nxt = [{"date": day(d), "time": pd.Timestamp(s).tz_convert("America/New_York").strftime("%-I:%M %p ET"), "opp": a if h == code else h, "home": h == code, "id": f"game-{i}"}
           for d, s, h, a, i in games]
    # the roster: everyone whose latest game was for this team
    p = pd.read_sql("SELECT player_id, player_name AS name, matchup, pts, reb, ast, min FROM games WHERE season_id = ? AND substr(matchup, 1, 3) = ?", conn, params=[SID, code])
    latest, hurt = _latest_teams(conn), _hurt(conn)
    p = p[p["player_id"].map(latest) == code]
    r = p.groupby("player_id").agg(name=("name", "last"), gp=("pts", "size"), mpg=("min", "mean"), pts=("pts", "mean"), reb=("reb", "mean"), ast=("ast", "mean")).reset_index()
    r = r[r["gp"] >= 3].sort_values("mpg", ascending=False).head(12)
    roster = [{"id": int(i.player_id), "name": i.name_, "gp": int(i.gp), "mpg": round(i.mpg, 1), "pts": round(i.pts, 1), "reb": round(i.reb, 1), "ast": round(i.ast, 1),
               "out": (hurt.get(key(i.name_)) or {}).get("status") == "Out"} for i in r.rename(columns={"name": "name_"}).itertuples()]
    injuries = [{"name": q["name"], **hurt[key(q["name"])]} for q in roster if (hurt.get(key(q["name"])) or {}).get("status") == "Out"]
    codes = {t for t, in conn.execute("SELECT DISTINCT team FROM team_games WHERE team_id = ?", (team_id,))}
    seasons = {(t, s) for t, s in conn.execute("SELECT DISTINCT team, season FROM team_games WHERE team_id = ?", (team_id,))}
    titles = sorted((s for s, t in conn.execute("SELECT season, team FROM champions") if t in codes and (t, s) in seasons), reverse=True)
    return {"team": code, "name": nick(code), "conference": conf.title(), "record": f"{row['w']}-{row['l']}", "place": row["rank"], "gb": row["gb"], "streak": row["streak"], "l10": row["l10"],
            "facts": [{"name": "Points a game", "value": f"{scoring[code]:.1f}", "rank": rank(scoring)}, {"name": "Points allowed", "value": f"{defense[code]:.1f}", "rank": rank(defense, True)},
                      {"name": "Average margin", "value": f"{mine['margin'].mean():+.1f}", "rank": rank(g.groupby("team")["margin"].mean())},
                      {"name": "At home", "value": rec(mine[home])}, {"name": "On the road", "value": rec(mine[~home])}, {"name": "Decided by 5 or less", "value": rec(mine[close])}],
            "results": results, "next": nxt, "roster": roster, "injuries": injuries, "years": _years(conn, team_id), "titles": [int(s[:4]) + 1 for s in titles], **team_facts.summary(conn, code), **x}


# ---------------------------------------------------------------- a player

def _missed(pid, name, n=5):
    """His last n seasons' games missed, newest first (engine/handlers.py availability)."""
    from engine.handlers import availability
    try:
        t = availability({"player": name})["table"].head(n)
    except Exception:               # no schedule for his team: the page goes without
        return []
    return [{"season": r.season, "gp": int(r.gp), "of": int(r.team_games), "missed": int(r.missed), "row": int(r.longest_out)} for r in t.itertuples()]


HONORS = (("mvp", "MVP"), ("finals_mvp", "Finals MVP"), ("dpoy", "Defensive Player of the Year"), ("all_nba", "All-NBA"), ("all_defensive", "All-Defensive"), ("all_star", "All-Star"))


def player(conn, pid, extras=None):
    from engine import champions
    from engine.advanced import key
    x = extras or {}
    g = pd.read_sql("SELECT season_id, game_id, player_name AS name, game_date, matchup, wl, min, fgm, fga, fg3m, fg3a, ftm, fta, reb, ast, stl, blk, tov, pts FROM games WHERE player_id = ?",
                    conn, params=[int(pid)])
    if g.empty:
        return None
    g["date"] = pd.to_datetime(g["game_date"], format="%b %d, %Y")
    g = g.sort_values("date").reset_index(drop=True)
    g["y"], g["team"] = g["season_id"].astype(str).str[1:].astype(int), g["matchup"].str[:3]
    name = g["name"].iloc[-1]
    seasons = []
    for y, s in g.groupby("y"):
        shots = s["fga"].sum() + 0.44 * s["fta"].sum()
        seasons.append({"season": _label(int(y)), "team": "/".join(dict.fromkeys(s["team"])), "gp": len(s), **{k: _mean(s[k].dropna()) for k, _ in LINE},
                        "fg": _ratio(s["fgm"].sum(), s["fga"].sum()), "fg3": _ratio(s["fg3m"].sum(), s["fg3a"].sum()), "ft": _ratio(s["ftm"].sum(), s["fta"].sum()),
                        "ts": _ratio(s["pts"].sum(), 2 * shots)})
    now = g[g["y"] == YEAR]
    line = []
    if len(now) >= 3:
        lg = pd.read_sql(f"SELECT player_id, COUNT(*) AS gp, {', '.join(f'AVG({k}) AS {k}' for k, _ in LINE)} FROM games WHERE season_id = ? GROUP BY player_id", conn, params=[SID]).set_index("player_id")
        lg = lg[(lg["gp"] >= lg["gp"].max() * 0.5) | (lg.index == int(pid))]
        line = [{"name": label, "value": f"{now[k].mean():.1f}", "rank": int(lg[k].rank(ascending=False, method="min")[int(pid)]) if len(now) >= lg["gp"].max() * 0.5 else None} for k, label in LINE]
    won = {}
    for a, s in conn.execute("SELECT award, season FROM player_awards WHERE player_id = ? ORDER BY season", (int(pid),)):
        won.setdefault(a, set()).add(int(s[:4]) + 1)
    titles = champions.player_titles(conn, int(pid))
    honors = ([{"name": "Champion", "years": sorted(int(s[:4]) + 1 for s in titles["season"])}] if titles is not None and len(titles) else [])
    honors += [{"name": label, "years": sorted(won[a])} for a, label in HONORS if a in won]
    highs = []
    for k, label in LINE:
        if g[k].notna().any() and g[k].max() > 0:
            b = g.loc[g[k].idxmax()]
            highs.append({"name": label, "value": int(b[k]), "text": f"{'at' if '@' in b['matchup'] else 'vs'} {b['matchup'][-3:]}, {b['date'].strftime('%b %-d, %Y')}"})
    ranks = []
    totals = conn.execute("SELECT pts, reb, ast, stl, blk, fg3m FROM career_totals WHERE player_id = ?", (int(pid),)).fetchone()
    for (k, label), v in zip((LINE[0], LINE[1], LINE[2], LINE[3], LINE[4], LINE[5]), totals or ()):
        if v:
            place = conn.execute(f"SELECT COUNT(*) + 1 FROM career_totals WHERE {k} > ?", (v,)).fetchone()[0]
            ranks.append({"name": label, "value": f"{int(v):,}", "rank": int(place) if place <= 250 else None})
    po = pd.read_sql("SELECT pts, reb, ast, wl FROM playoff_games WHERE player_id = ?", conn, params=[int(pid)])
    born = conn.execute("SELECT birthdate FROM player_bio WHERE player_id = ?", (int(pid),)).fetchone()
    active = bool(len(now) or g["y"].max() >= YEAR - 1)
    age = int((pd.Timestamp.now() - pd.Timestamp(born[0])).days / 365.25) if born and born[0] and active else None
    hurt = _hurt(conn).get(key(name)) if len(now) else None
    last = [{"date": r.date.strftime("%b %-d"), "opp": r.matchup[-3:], "home": "@" not in r.matchup, "won": r.wl == "W", "pts": int(r.pts), "reb": int(r.reb), "ast": int(r.ast),
             "fg": f"{int(r.fgm)}-{int(r.fga)}", "fg3": f"{int(r.fg3m)}-{int(r.fg3a)}", "id": r.game_id} for r in now.tail(5).iloc[::-1].itertuples()]
    return {"id": int(pid), "name": name, "team": g["team"].iloc[-1] if active else None, "active": active, "age": age,
            "span": f"{_label(int(g['y'].min()))[:4]} to {'now' if active else int(g['y'].max()) + 1}", "gp": len(now), "line": line, "honors": honors, "career": ranks,
            "games": len(g), "averages": {k: _mean(g[k].dropna()) for k, _ in LINE[:3]}, "seasons": seasons[::-1], "highs": highs, "last": last,
            "playoffs": {"gp": len(po), "w": int((po["wl"] == "W").sum()), "l": int((po["wl"] == "L").sum()), **{k: _mean(po[k]) for k in ("pts", "reb", "ast")}} if len(po) else None,
            "injury": hurt if hurt and hurt["status"] in ("Out", "Day-To-Day") else None, "missed": _missed(int(pid), name) if active else [], **x}
