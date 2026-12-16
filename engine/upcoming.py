"""Coming up: all-time milestones active players should reach this season.

For every active player on an all-time top-25 list (points, assists,
rebounds, steals, blocks, threes):

- the gap to each player above him, from the all-time board (refreshed daily);
- his pace: this season's total divided by the days since his team's first
  game, so missed games count (refreshed daily);
- the date: today plus gap / pace, if that falls before his team's season ends
  (games left / the team's games per day so far).

Passing another active player uses the difference in their paces. Round-number
milestones (every 1,000 points, 500 assists or rebounds, 100 steals, blocks or
threes) are included for players in the all-time top 10.

Head coaches get the same treatment for career regular-season wins (from the
coach-by-game table, engine/coaches.py): passing coaches above them in the top 25,
and every 100th win from the 300th.
"""

import math
from datetime import date, timedelta

import pandas as pd

from engine.vocab import CURRENT_SEASON

STATS = {"pts": ("points", 1000), "ast": ("assists", 500), "reb": ("rebounds", 500),
         "stl": ("steals", 100), "blk": ("blocks", 100), "fg3m": ("threes", 100)}
MIN_GP = 5
SEASON_GAMES = 82
TOP_COACHES = 25        # passing milestones only within the career-wins top 25
MIN_COACH_MARK = 300    # every 100th win from the 300th


def ordinal(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def refresh(conn):
    """This season's totals and team results, at most once a day."""
    from engine import careers, team_seasons
    from engine.fetch import _last_refresh, _mark_refreshed, offline
    today = date.today().isoformat()
    if offline() or _last_refresh(conn, "upcoming") == today:
        return
    careers.backfill(conn, seasons=[CURRENT_SEASON])
    team_seasons.fetch(conn, progress=lambda *_: None)
    from engine import coaches
    if conn.execute("SELECT name FROM sqlite_master WHERE name = 'wiki_pages'").fetchone():
        coaches.build(conn, progress=lambda *_: None)   # assign the new games to coaches
    _mark_refreshed(conn, "upcoming")


def _team_clock(conn):
    """Per team: first and last game date this season and games played."""
    g = pd.read_sql("SELECT team, game_date FROM team_games WHERE season = ?", conn, params=[CURRENT_SEASON])
    if g.empty:
        return {}, None
    g["game_date"] = pd.to_datetime(g["game_date"])
    as_of = g["game_date"].max().date()
    out = {}
    for team, d in g.groupby("team"):
        first = d["game_date"].min().date()
        days = max((as_of - first).days + 1, 1)
        out[team] = {"first": first, "games": len(d), "per_day": len(d) / days}
    return out, as_of


def build(conn):
    from engine.fetch import ensure_all_time_leaders
    ensure_all_time_leaders(conn)
    board = pd.read_sql("SELECT * FROM all_time_leaders", conn)
    season = pd.read_sql("SELECT * FROM season_totals_all WHERE season = ?", conn, params=[CURRENT_SEASON])
    clock, as_of = _team_clock(conn)
    if board.empty or season.empty or not clock:
        return {"as_of": None, "items": []}
    league_per_day = sum(c["per_day"] for c in clock.values()) / len(clock)
    league_first = min(c["first"] for c in clock.values())

    def pace(pid, stat):
        """(per day, per game, gp, days left in his team's season) or None."""
        rows = season[season["player_id"] == pid]
        if rows.empty:
            return None
        r = rows.iloc[0]
        if (r["gp"] or 0) < MIN_GP or not r[stat]:
            return None
        c = clock.get(r["team"])
        first = c["first"] if c else league_first
        days = max((as_of - first).days + 1, 1)
        per_day_team = c["per_day"] if c else league_per_day
        games_left = SEASON_GAMES - (c["games"] if c else per_day_team * days)
        return {"per_day": float(r[stat]) / days, "per_game": float(r[stat]) / float(r["gp"]),
                "gp": int(r["gp"]), "days_left": max(games_left, 0) / per_day_team}

    items = []
    for stat, (noun, step) in STATS.items():
        b = board[board["stat"] == stat].sort_values("rank").reset_index(drop=True)
        for i, me in b.iterrows():
            if not me["active"]:
                continue
            mine = pace(int(me["player_id"]), stat)
            if not mine:
                continue
            base = {"stat": stat, "noun": noun, "player": me["player_name"], "player_id": int(me["player_id"]),
                    "rank": int(me["rank"]), "total": float(me["value"]), "per_game": mine["per_game"]}
            # players above him on the list
            for _, other in b.iloc[:i].iloc[::-1].iterrows():
                gap = float(other["value"]) - float(me["value"])
                if gap <= 0:
                    continue
                rate = mine["per_day"]
                if other["active"]:
                    theirs = pace(int(other["player_id"]), stat)
                    rate -= theirs["per_day"] if theirs else 0.0
                if rate <= 0:
                    continue
                days = gap / rate
                if days > mine["days_left"]:
                    break   # higher players are further away still
                items.append({**base, "kind": "pass", "passes": other["player_name"],
                              "passes_id": int(other["player_id"]), "passes_active": bool(other["active"]),
                              "passes_total": float(other["value"]), "new_rank": int(other["rank"]),
                              "gap": gap, "days": days, "games": math.ceil(gap / mine["per_game"])
                              if not other["active"] else None})
            # round numbers for the all-time top 10
            if int(me["rank"]) <= 10:
                mark = (math.floor(float(me["value"]) / step) + 1) * step
                gap = mark - float(me["value"])
                days = gap / mine["per_day"]
                if days <= mine["days_left"]:
                    items.append({**base, "kind": "mark", "mark": mark, "gap": gap, "days": days,
                                  "games": math.ceil(gap / mine["per_game"])})
    items += coach_items(conn, clock, as_of)
    for it in items:
        it["date"] = (as_of + timedelta(days=math.ceil(it["days"]))).isoformat()
        if "text" not in it:
            it["text"] = describe(it)
    items.sort(key=lambda it: it["days"])
    return {"as_of": as_of.isoformat(), "items": items}


def describe(it):
    n = lambda v: f"{int(round(v)):,}"
    if it["kind"] == "pass":
        head = (f"{it['player']} passes {it['passes']} for {ordinal(it['new_rank'])} in career {it['noun']}")
        how = f"{n(it['gap'])} to go"
        if it["games"]:
            how += f": about {_games(it['games'])} at his {it['per_game']:.1f} a game"
        elif it["passes_active"]:
            how += f", and {it['passes']} is still adding to his total"
    else:
        head = f"{it['player']} reaches {n(it['mark'])} career {it['noun']}"
        how = f"{n(it['gap'])} to go: about {_games(it['games'])} at his {it['per_game']:.1f} a game"
    return {"head": head, "how": how}


def _games(k):
    return "1 game" if k == 1 else f"{k} games"


def coach_items(conn, clock, as_of):
    """Coaching-wins milestones for every team's current coach."""
    from engine import coach_stats, coaches
    cg, _ = coaches.load(conn)
    if cg.empty or not clock:
        return []
    car = coach_stats.careers(cg).reset_index(drop=True)
    wins = dict(zip(car["coach"], car["wins"]))
    rank = {c: i + 1 for i, c in enumerate(car["coach"])}
    cur = cg[cg["season"] == CURRENT_SEASON].sort_values("game_date")
    pace = {}
    for team, g in cur.groupby("team"):
        coach = g["coach"].iloc[-1]
        mine = g[g["coach"] == coach]
        c = clock.get(team)
        if len(mine) < MIN_GP or not c:
            continue
        first = date.fromisoformat(str(mine["game_date"].iloc[0])[:10])
        days = max((as_of - first).days + 1, 1)
        w = int(mine["win"].sum())
        pace[coach] = {"team": team, "per_day": w / days, "per_game": w / len(mine),
                       "days_left": max(SEASON_GAMES - c["games"], 0) / c["per_day"]}
    items = []
    for coach, me in pace.items():
        if me["per_day"] <= 0:
            continue
        total = wins[coach]
        base = {"stat": "coach_wins", "noun": "coaching wins", "player": coach, "player_id": None,
                "rank": rank[coach], "total": float(total), "per_game": me["per_game"], "coach": True}
        pct = f"{me['per_game']:.3f}".lstrip("0")
        # coaches above him, within the all-time top 25
        for other in car["coach"].iloc[:min(rank[coach] - 1, TOP_COACHES)].iloc[::-1]:
            gap = wins[other] - total + 1          # one more win to pass
            rate = me["per_day"] - (pace[other]["per_day"] if other in pace else 0.0)
            if rate <= 0:
                continue
            days = gap / rate
            if days > me["days_left"]:
                break
            how = f"{_wins(gap)} to go"
            how += (f", and {other} is still adding to his total" if other in pace else
                    f": about {_games(math.ceil(gap / me['per_game']))} at his {pct} pace this season")
            items.append({**base, "kind": "pass", "passes": other, "new_rank": rank[other], "gap": gap,
                          "days": days, "text": {"head": f"Coach {coach} passes {other} for "
                                                         f"{ordinal(rank[other])} in career wins",
                                                 "how": how}})
        mark = (total // 100 + 1) * 100
        gap = mark - total
        days = gap / me["per_day"]
        if mark >= MIN_COACH_MARK and days <= me["days_left"]:
            items.append({**base, "kind": "mark", "mark": mark, "gap": gap, "days": days,
                          "text": {"head": f"Coach {coach} reaches {mark:,} career wins",
                                   "how": f"{_wins(gap)} to go: about "
                                          f"{_games(math.ceil(gap / me['per_game']))} at his {pct} pace "
                                          f"this season"}})
    return items


def _wins(k):
    return "1 win" if k == 1 else f"{k} wins"
