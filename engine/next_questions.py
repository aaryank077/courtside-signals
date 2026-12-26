"""What to ask next: a few questions that follow from an answer.

Each candidate is one that's true to ask right now: "Lakers without Luka
Dončić" only when he has missed games, "Where does Jokić rank for MVP?" only
when he's in our top ten, "last 5 games" only when he's hot. Then the best few
are kept, no two of the same kind and none like the question just answered.
Every one is checked with the parser, so a button always has an answer.
"""

import json

import pandas as pd

from engine.vocab import CURRENT_SEASON, TEAMS

SHOWN = 4
STANDOUT = {"fg3_pct": "three point percentage", "opp_fg3_pct": "opponent three point percentage", "pace": "pace", "tov": "turnovers per game", "ast": "assists per game",
            "reb": "rebounds per game", "fg3m": "threes per game", "ortg": "offensive rating"}
HOT = 5                 # points a game above his season average over the last five
ALL_TIME = {"pts": ("points", 60), "reb": ("rebounds", 40), "ast": ("assists", 40), "blk": ("blocks", 30), "stl": ("steals", 30), "fg3m": ("threes", 30)}
WILL_ASK = {"Likely": 7, "Could go either way": 8, "Unlikely": 6}        # season-win marks worth asking about


def nick(team):
    """'Spurs', '76ers': the team as a fan says it."""
    word = (TEAMS.get(team) or [team])[0]
    return word if word[:1].isdigit() else word.title()


def stored(conn):
    """The daily models' latest results, without working any out."""
    try:
        rows = conn.execute("SELECT key, body FROM projections_cache ORDER BY day").fetchall()
    except Exception:
        return {}
    return {k.split("@")[0]: json.loads(v) for k, v in rows if k.split("@")[0] in ("awards", "power", "wins")}


def context(conn, projections=None):
    """This season at a glance: everything the candidates are chosen from."""
    projections = projections or stored(conn)
    from engine import breakout, clutch, preview
    from engine.advanced import key
    g = pd.read_sql("SELECT player_id, player_name AS name, game_date, substr(matchup, 1, 3) AS team, pts, reb, ast, min FROM games WHERE season_id = ?",
                    conn, params=[f"2{CURRENT_SEASON[:4]}"])
    if g.empty:
        return None
    g["date"] = pd.to_datetime(g["game_date"], format="%b %d, %Y")
    g = g.sort_values("date")
    honors = preview.honors_count(conn)
    tg = pd.read_sql("SELECT team, game_date FROM team_games WHERE season = ? AND wl IS NOT NULL", conn, params=[CURRENT_SEASON])
    tg["date"] = pd.to_datetime(tg["game_date"])
    played = {t: x["date"].sort_values() for t, x in tg.groupby("team")}
    try:
        hurt = {key(n) for n, s in conn.execute("SELECT player, status FROM injury_report") if s == "Out"}
    except Exception:
        hurt = set()
    people = {}
    for pid, x in g.groupby("player_id"):
        team, ppg = x["team"].iloc[-1], x["pts"].mean()
        h = honors.get(int(pid), {})
        if not (h.get("recent") or ppg >= 18) or len(x) < 3:
            continue
        his = played.get(team, pd.Series(dtype="datetime64[ns]"))
        since = his[his >= x[x["team"] == team]["date"].min()]
        name = x["name"].iloc[-1]
        people[name] = {"id": int(pid), "team": team, "ppg": ppg, "rpg": x["reb"].mean(), "gp": len(x), "missed": max(len(since) - int((x["team"] == team).sum()), 0),
                        "out": key(name) in hurt or bool(len(his) and (his > x["date"].max()).sum() >= 3),
                        "hot": x["pts"].tail(5).mean() - ppg if len(x) >= 12 else 0.0, "weight": ppg + 1.5 * h.get("all_nba", 0)}
    ids = {p["id"]: n for n, p in people.items()}
    for r in clutch.season(conn, CURRENT_SEASON).head(10).to_dict("records"):
        if r["player_id"] in ids:
            people[ids[r["player_id"]]]["clutch"] = int(r["rank"])
    totals = pd.read_sql(f"SELECT player_id, player_name, gp, {', '.join(ALL_TIME)} FROM career_totals", conn).set_index("player_id")
    ranks = totals[list(ALL_TIME)].rank(ascending=False, method="min")
    for name, p in people.items():
        p["jump"] = breakout.jump(conn, p["id"]) if p["gp"] >= 10 and p["ppg"] >= 18 else None
    ages = dict(conn.execute("SELECT player_id, birthdate FROM player_bio WHERE birthdate IS NOT NULL").fetchall())
    form = {}
    for t, wl in pd.read_sql("SELECT team, wl FROM team_games WHERE season = ? AND wl IS NOT NULL ORDER BY game_date", conn, params=[CURRENT_SEASON]).groupby("team")["wl"]:
        last = list(wl)[-10:]
        form[t] = last.count("W")
    # what each team is best or worst at, among numbers a fan would ask about
    from engine import team_facts as F
    now, standout = F.box(conn), {}
    now = now[now["y"] == F.YEAR]
    for stat, words in STANDOUT.items():
        r = F.value(now, stat, "team").rank(ascending=F.STATS[stat][2], method="min")
        for t, place in r.items():
            standout.setdefault(t, []).append((min(place, 31 - place), words))
    pr = projections or {}
    races = {r["id"]: r["players"] for r in (pr.get("awards") or {}).get("races", [])}
    return {"people": people, "standout": {t: sorted(v) for t, v in standout.items()}, "form": form, "ranks": ranks, "names": totals["player_name"].to_dict(), "ages": ages,
            "mvp": [p["player"] for p in races.get("mvp", [])], "dpoy": [p["player"] for p in races.get("dpoy", [])][:5],
            "power": {t["team"]: t["rank"] for t in (pr.get("power") or {}).get("teams", [])},
            "wins": {t["team"]: t["marks"] for t in (pr.get("wins") or {}).get("teams", [])}}


def for_player(name, c):
    """[(interest, question, category)] about one player."""
    out, p = [], c["people"].get(name)
    add = lambda score, q, cat: out.append((score, q, cat))
    pid = p["id"] if p else next((i for i, n in c["names"].items() if n == name), None)
    best = None
    if pid in c["ranks"].index:
        for stat, (word, deep) in ALL_TIME.items():
            r = c["ranks"].at[pid, stat]
            if r <= deep and (best is None or r / deep < best[0]):
                best = (r / deep, word)
    if best:
        add(7.5 - 2 * best[0], f"Where does {name} rank all-time in {best[1]}?", "all_time")
    add(5, f"{name} most points in a game", "best_games")
    if not p:                                   # retired, or barely played this season
        add(5.5, f"{name}'s best season", "best_season")
        add(4, f"How many 40-point games does {name} have?", "game_count")
        add(3, f"{name} career stats", "career_stat")
        return out
    if name in c["mvp"]:
        i = c["mvp"].index(name)
        add(8.5 - 0.4 * i, f"Where does {name} rank for MVP?", "award_race")
        rival = c["mvp"][i - 1] if i else next(iter(c["mvp"][1:]), None)
        if rival:
            add(6.5, f"{name} vs {rival} shooting", "compare_shots")
    elif name in c["dpoy"]:
        add(7.5, f"Where does {name} rank for DPOY?", "award_race")
    if p["jump"] is not None and p["jump"] >= 5:
        add(8, f"Is {name} breaking out?", "breakout")
    if p["missed"] >= 4 and p["gp"] >= 4:
        add(9 if p["out"] else 5.5, f"{nick(p['team'])} without {name}", "without")
    if p.get("clutch"):
        add(7.4 - 0.2 * p["clutch"], f"{name} clutch points this season", "clutch")
    if abs(p["hot"]) >= HOT:
        add(7.2, f"{name} last 5 games", "recent_games")
    add(5.8, f"Where does {name} shoot best?", "shot_value")
    if p["ppg"] >= 22:
        add(5.6, f"How many {40 if p['ppg'] >= 25 else 30}-point games does {name} have?", "game_count")
    born = c["ages"].get(p["id"])
    if born and (pd.Timestamp.now() - pd.Timestamp(born)).days / 365.25 < 24 and p["ppg"] >= 18:
        add(6.8, f"{name} vs {'Tim Duncan' if p['rpg'] >= 9 else 'LeBron James'} at the same age", "compare_at_age")
    add(4.2, f"Which team does {name} lose the most to?", "record_by_opponent")
    return out


def for_team(team, c):
    out, t = [], nick(team)
    add = lambda score, q, cat: out.append((score, q, cat))
    rank = c["power"].get(team)
    if rank:
        add(7 if rank <= 12 else 3, f"Are the {t} real contenders?", "power_rankings")
    marks = [(WILL_ASK[word], int(m)) for m, word in (c["wins"].get(team) or {}).items() if word in WILL_ASK]
    if marks:
        score, m = max(marks)
        add(score - 0.6, f"Will the {t} win {m} games?", "season_wins")
    if c["form"].get(team) in (0, 1, 2, 8, 9, 10):
        add(7.3, f"{t} last 10 games", "team_form")
    add(6 if not rank or rank > 12 else 5, f"What do the {t} struggle with?", "team_profile")
    add(3.5, f"Who leads the {t} in scoring?", "league_leaders")
    # one thing they're near the top or bottom of the league in
    for edge, words in (c.get("standout") or {}).get(team, [])[:1]:
        add(6.9 if edge <= 2 else 6.2 if edge <= 4 else 3, f"{t} {words}", "team_stat")
    add(5.6, f"{t} record against winning teams", "team_split")
    add(5.3, f"{t} all time leading scorer", "franchise_leaders")
    add(4.9, f"{t} best season ever", "team_history")
    add(4.6, f"{t} longest winning streak", "team_streak")
    add(4.4, f"{t} most threes in a game", "team_game")
    for name, p in sorted(((n, p) for n, p in c["people"].items() if p["team"] == team), key=lambda x: -x[1]["weight"])[:3]:
        out += [(score - 0.8, q, cat) for score, q, cat in for_player(name, c) if score >= 6.5]
    return out


def for_everyone(c):
    lead = c["mvp"][0] if c["mvp"] else None
    out = [(5, "MVP race", "award_race"), (4.8, "Power rankings", "power_rankings"), (4.4, "Who has the most 40-point games this season?", "big_game"),
           (4.2, "Most clutch points this season", "clutch"), (3.8, "Which teams have the biggest injury problems?", "injuries")]
    return out + ([(s - 3, q, cat) for s, q, cat in for_player(lead, c)] if lead else [])


def everything(c):
    """Every question these can suggest, for the daily job to prepare."""
    out = [x for n in c["people"] for x in for_player(n, c)] + [x for t in TEAMS for x in for_team(t, c)] + for_everyone(c)
    return list(dict.fromkeys(q for _, q, _ in sorted(out, key=lambda x: -x[0])))


def pick(candidates, asked="", category=None, n=SHOWN):
    """The best n: one of each kind, none of the answer's own kind, each of which the parser reads as meant."""
    from engine.parser import normalize
    from engine.preview import _gate
    out, kinds, skip = [], {category}, normalize(asked)
    for score, q, cat in sorted(candidates, key=lambda x: -x[0]):
        if cat in kinds or normalize(q) == skip or not _gate([(q, cat.split(" (")[0])]):
            continue
        kinds.add(cat)
        out.append(q)
        if len(out) == n:
            break
    return out


LINES = ["How rare is a 50-point, 10-rebound game?", "How rare is a 30-point, 20-rebound game?", "How rare is a 20-assist triple-double?", "How rare is a 10-block game?"]


def _chain(category, params, c):
    """The natural next one of the same kind: the Finals before, another stat line, the other award."""
    if category == "series_recap" and params.get("season"):
        year = int(str(params["season"])[:4])
        return [(8.5, f"What decided the {year} Finals?", "series_recap (before)")]
    if category == "big_game":
        return [(6, LINES[len(str(params)) % len(LINES)], "big_game (another)")]
    # the same stat, for everyone: "Wembanyama blocks vs the Kings" -> who leads the league in blocks
    stat = params.get("stat") or next(iter(params.get("stats") or []), None) or (next(iter(params.get("conditions") or {}), None) if category == "game_count" else None)
    if stat in ALL_TIME and category != "award_race":
        word = ALL_TIME[stat][0]
        return [(7.1, f"Who leads the league in {word}?", "league_leaders"), (6.2, f"Who has the most career {word}?", "all_time")]
    if category == "award_race":
        return [(8.6, "MVP race" if params.get("award") == "dpoy" else "DPOY race", "award_race (other)")]
    return []


def suggest(body, c):
    """Up to four follow-ups for an answer (the JSON the page gets)."""
    if not c:
        return []
    params = body.get("params") or {}
    if body.get("category") == "partial" and (body.get("nearby")):
        return [body["nearby"], *[q for q in suggest({**body, "nearby": None}, c) if q != body["nearby"]]][:SHOWN]
    players = [p["name"] for p in body.get("players") or []]
    named = [x for x in [params.get("player"), *(params.get("players") or [])] if x]
    teams = [t for t in (params.get("team"), params.get("opponent"), *(params.get("teams") or [])) if t in TEAMS]
    pool = []
    if len(players) >= 2:
        a, b = players[:2]
        pool += [(9, f"{a} vs {b} shooting", "compare_shots"), (8.8, f"{a} vs {b} head to head", "player_h2h"), (7, f"{a} vs {b} at the same age", "compare_at_age")]
        both = a in c["people"] and b in c["people"]
        pool = [x for x in pool if both or x[2] == "compare_at_age"]
    for i, name in enumerate(players[:2] if named else players[:1]):
        pool += [(s - 0.3 * i, q, cat) for s, q, cat in for_player(name, c)]
        if not teams and name in c["people"]:
            pool += [(s - 1.5, q, cat) for s, q, cat in for_team(c["people"][name]["team"], c) if cat in ("power_rankings", "season_wins", "team_form")]
    pool += _chain(body.get("category"), params, c)
    if body.get("category") == "power_rankings" and not teams:
        teams = sorted(c["power"], key=c["power"].get)[:2]
    if (body.get("category") or "").startswith("team_") and not teams:
        pool += [(6.6, "Which team shoots the best from three?", "team_rank"), (6.4, "Best record in close games this season", "team_split"), (6.2, "Longest winning streak ever", "team_streak"),
                 (6, "Best offense ever", "team_rank (ever)"), (5.8, "NBA championships by team", "team_history"), (5.7, "How rare is a 150-point team game?", "team_rare"), (5.6, "Most threes by a team in a game", "team_game"), (5.4, "Youngest team in the NBA", "ages")]
    for i, t in enumerate(teams[:2]):
        pool += [(s - 0.3 * i - (1 if players else 0), q, cat) for s, q, cat in for_team(t, c)]
    pool += [(s - 2, q, cat) for s, q, cat in for_everyone(c)]
    return pick(pool, body.get("question") or "", body.get("category"))
