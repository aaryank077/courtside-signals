"""The league's biggest names, always watched for a story.

A hand-picked list of the players and teams most people follow. Every time
the findings rebuild (every 30 minutes, engine/snapshots.py), scan() looks
through them for something newsworthy and ranks it:

players
- hot / cold: his last 10 games against his season (points, true shooting)
- up / down on last season: points a game
- missing time: games missed this season, or out right now

teams
- streaks: five or more straight wins or losses
- swings: win % far above or below last season's

Each find is a short headline with the question that answers it. The
"Watching the stars" story shows the biggest ones; other stories that pick a
subject (breakouts, the team paradox) prefer these names when they qualify.
"""

import pandas as pd

from engine.vocab import CURRENT_SEASON

PLAYERS = [
    "LeBron James", "Stephen Curry", "Kevin Durant", "Giannis Antetokounmpo", "Nikola Jokić",
    "Luka Dončić", "Shai Gilgeous-Alexander", "Victor Wembanyama", "Joel Embiid", "Jayson Tatum",
    "Anthony Edwards", "Jalen Brunson", "Anthony Davis", "Ja Morant", "Devin Booker",
    "Donovan Mitchell", "Tyrese Haliburton", "Cooper Flagg", "Kawhi Leonard", "Jimmy Butler III",
    "Damian Lillard", "Trae Young", "Paolo Banchero", "Zion Williamson", "Kyrie Irving",
    "Jaylen Brown", "De'Aaron Fox", "Tyrese Maxey", "Cade Cunningham", "LaMelo Ball",
]
TEAMS = ["LAL", "GSW", "BOS", "NYK", "CHI", "MIA", "PHI", "DAL", "OKC", "SAS", "DEN", "MIL", "PHX", "CLE"]


def is_marquee_player(name):
    return name in PLAYERS


def _sid(season):
    return "2" + season[:4]


def _prev(season):
    y = int(season[:4]) - 1
    return f"{y}-{str(y + 1)[-2:]}"


def _ts(d):
    shots = d["fga"].sum() + 0.44 * d["fta"].sum()
    return d["pts"].sum() / (2 * shots) if shots else float("nan")


def scan_players(conn, season=CURRENT_SEASON):
    from engine import roster
    ids = {p["full_name"]: p["id"] for p in roster.get_players() if p["full_name"] in PLAYERS}
    if not ids:
        return []
    q = ",".join("?" * len(ids))
    g = pd.read_sql(f"SELECT player_id, player_name, season_id, game_date, matchup, pts, fga, fta, min FROM games "
                    f"WHERE player_id IN ({q}) AND season_id IN (?, ?)", conn,
                    params=[*ids.values(), _sid(season), _sid(_prev(season))])
    if g.empty:
        return []
    g["date"] = pd.to_datetime(g["game_date"], format="mixed")
    tg = pd.read_sql("SELECT team, game_date FROM team_games WHERE season = ?", conn, params=[season])
    tg["date"] = pd.to_datetime(tg["game_date"], format="mixed")
    finds = []
    for (pid, name), d in g.groupby(["player_id", "player_name"]):
        now = d[(d["season_id"] == _sid(season)) & (d["min"] > 0)].sort_values("date")
        then = d[(d["season_id"] == _sid(_prev(season))) & (d["min"] > 0)]
        first = name
        if len(now) >= 12:
            last10 = now.tail(10)
            ppg, l10 = now["pts"].mean(), last10["pts"].mean()
            if abs(l10 - ppg) >= 4:
                hot = l10 > ppg
                finds.append({"subject": name, "kind": "hot" if hot else "cold", "score": abs(l10 - ppg) / 4,
                              "headline": f"{first} is {'on a tear' if hot else 'in a slump'}: {l10:.1f} points a game over "
                                          f"his last 10, against {ppg:.1f} for the season.",
                              "ask": f"{name} last 10 games", "then": round(ppg, 1), "now": round(l10, 1),
                              "big": f"{l10:.1f}", "small": f"{name}: points a game over his last 10 ({ppg:.1f} for the season)",
                              "then_label": "season", "now_label": "last 10"})
            ts_s, ts_10 = _ts(now), _ts(last10)
            if abs(ts_10 - ts_s) >= 0.06:
                better = ts_10 > ts_s
                finds.append({"subject": name, "kind": "shooting", "score": abs(ts_10 - ts_s) / 0.06 * 0.8,
                              "headline": f"{first} is shooting {'far better' if better else 'far worse'} lately: "
                                          f"{ts_10:.1%} true shooting over his last 10, {ts_s:.1%} for the season.",
                              "ask": f"{name} shooting this season",
                              "big": f"{ts_10:.0%}", "small": f"{name}: true shooting over his last 10 ({ts_s:.0%} for the season)"})
        if len(now) >= 10 and len(then) >= 30:
            ppg, prev = now["pts"].mean(), then["pts"].mean()
            if abs(ppg - prev) >= 4:
                up = ppg > prev
                finds.append({"subject": name, "kind": "up" if up else "down", "score": abs(ppg - prev) / 4,
                              "headline": f"{first} is scoring {ppg:.1f} a game, {'up' if up else 'down'} from {prev:.1f} last season.",
                              "ask": f"Is {name} breaking out?" if up else f"{name} stats this season",
                              "then": round(prev, 1), "now": round(ppg, 1), "then_label": "last season", "now_label": "this season",
                              "big": f"{prev:.1f} → {ppg:.1f}", "small": f"{name}: points a game, last season to this one"})
        # missing time: his team's games this season he didn't play
        if len(now) or len(then):
            team = (now if len(now) else d.sort_values("date"))["matchup"].iloc[-1][:3]
            sched = tg[tg["team"] == team]
            played = set(now["date"].dt.normalize())
            missed = int((~sched["date"].dt.normalize().isin(played)).sum()) if len(sched) else 0
            out_now = int((sched["date"] > now["date"].max()).sum()) if len(now) and len(sched) else len(sched)
            if len(sched) >= 10 and (missed >= 8 or out_now >= 4):
                if not len(now):
                    line = f"{first} hasn't played this season ({len(sched)} of his team's games)."
                elif out_now >= 4 and out_now == missed:
                    line = f"{first} has missed his team's last {out_now} games."
                else:
                    line = (f"{first} has missed {missed} of his team's {len(sched)} games"
                            + (f", including the last {out_now}" if out_now >= 4 else "") + ".")
                # an absence is news, but it shouldn't crowd out everything else
                finds.append({"subject": name, "kind": "missing", "score": min(1.6, max(missed / 8, out_now / 4) * 0.8),
                              "headline": line, "ask": f"{name} injury history",
                              "big": f"{missed} of {len(sched)}", "small": f"{name}: team games missed this season"})
    return finds


def scan_teams(conn, season=CURRENT_SEASON):
    from engine import champions
    tg = pd.read_sql("SELECT season, team, game_date, wl FROM team_games WHERE season IN (?, ?) AND team IN (%s)"
                     % ",".join("?" * len(TEAMS)), conn, params=[season, _prev(season), *TEAMS])
    tg = tg[tg["wl"].isin(["W", "L"])]
    if tg.empty:
        return []
    tg["date"] = pd.to_datetime(tg["game_date"], format="mixed")
    names = champions.team_names(conn)
    finds = []
    for team, d in tg.groupby("team"):
        now = d[d["season"] == season].sort_values("date")
        then = d[d["season"] == _prev(season)]
        if len(now) < 10:
            continue
        nick = champions.team_name(names, team, season).split()[-1]
        wl = list(now["wl"])
        run = 0
        for r in reversed(wl):
            if r != wl[-1]:
                break
            run += 1
        w, l = wl.count("W"), wl.count("L")
        if run >= 5:
            win = wl[-1] == "W"
            finds.append({"subject": nick, "team": team, "kind": "streak", "score": run / 5,
                          "headline": f"The {nick} have {'won' if win else 'lost'} {run} straight ({w}-{l}).",
                          "ask": f"What do the {nick} struggle with?" if not win else f"What are the {nick} good at?",
                          "big": f"{run} straight", "small": f"The {nick} have {'won' if win else 'lost'} {run} in a row ({w}-{l})"})
        if len(then) >= 60:
            pct, prev = w / (w + l), (then["wl"] == "W").mean()
            if abs(pct - prev) >= 0.2:
                better = pct > prev
                finds.append({"subject": nick, "team": team, "kind": "swing", "score": abs(pct - prev) / 0.2,
                              "headline": f"The {nick} are {w}-{l} ({f'{pct:.3f}'.lstrip('0')}) after {(then['wl'] == 'W').sum()}-"
                                          f"{(then['wl'] == 'L').sum()} last season.",
                              "ask": f"What {'are the ' + nick + ' good at' if better else 'do the ' + nick + ' struggle with'}?",
                              "big": f"{w}-{l}", "small": f"The {nick}, after {(then['wl'] == 'W').sum()}-{(then['wl'] == 'L').sum()} last season"})
    return finds


def scan(conn, season=CURRENT_SEASON, limit=6):
    """The biggest finds about marquee players and teams, one per subject."""
    players, teams = scan_players(conn, season), scan_teams(conn, season)
    finds = sorted(players + teams, key=lambda f: -f["score"])
    seen, per_kind, out = set(), {}, []
    team_kinds = {"streak", "swing"}
    for f in finds:
        if f["subject"] in seen or per_kind.get(f["kind"], 0) >= 2:
            continue
        seen.add(f["subject"])
        per_kind[f["kind"]] = per_kind.get(f["kind"], 0) + 1
        out.append(f)
    out = out[:limit]
    # a mix: at least two about teams when there are any
    have_teams = sum(1 for f in out if f["kind"] in team_kinds)
    extra = [f for f in sorted(teams, key=lambda f: -f["score"]) if f["subject"] not in {o["subject"] for o in out}]
    while have_teams < 2 and extra and out:
        drop = next((i for i in range(len(out) - 1, -1, -1) if out[i]["kind"] not in team_kinds), None)
        if drop is None:
            break
        out[drop] = extra.pop(0)
        have_teams += 1
    return sorted(out, key=lambda f: -f["score"])
