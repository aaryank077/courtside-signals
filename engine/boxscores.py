"""This season's games from ESPN's box scores, for machines NBA.com refuses.

stats.nba.com (what nba_api calls) and cdn.nba.com both turn away cloud
servers. ESPN's public scoreboard and box scores, which the live scores
already use, answer them, and have every number the daily update needs except
shot locations.

    refresh(conn)   # add the finished games we don't have; returns how many

ESPN has its own ids, so games are matched to the stored schedule by day and
teams, and players to the database by name. A player the database has never
seen (a call-up's first game) gets a temporary id, TEMP_ID + ESPN's, until the
next update from NBA.com replaces the season with the official log.

Every table the daily NBA.com update writes is rebuilt here from the same
player-game rows: games, career_totals, league_games, league_seasons,
team_games, season_totals_all, league_stats and all_time_leaders. The last
RECHECK_DAYS of games are read again each time, for the league's corrections.
"""

import gzip
import json
import time
import urllib.request

import pandas as pd

from engine.fetch import _say, no_network, with_retries
from engine.live import CODES
from engine.vocab import CURRENT_SEASON

BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
MONTH_URL = BASE + "/scoreboard?dates={month}&limit=400"     # ESPN takes a day or a month, not a range
BOX_URL = BASE + "/summary?event={event}"
RECHECK_DAYS = 3
FULL_GAME = 10            # players; fewer stored means the game isn't all there
TEMP_ID = 10 ** 9
STATUS = {"pre": 1, "in": 2, "post": 3}      # as the NBA's schedule numbers them
FINAL = 3

# ESPN box score field -> our column(s); "made-attempted" fields fill two
BOX = {"points": "pts", "rebounds": "reb", "assists": "ast", "turnovers": "tov", "steals": "stl",
       "blocks": "blk", "offensiveRebounds": "oreb", "defensiveRebounds": "dreb", "fouls": "pf",
       "plusMinus": "plus_minus", "minutes": "min"}
PAIRS = {"fieldGoalsMade-fieldGoalsAttempted": ("fgm", "fga"),
         "threePointFieldGoalsMade-threePointFieldGoalsAttempted": ("fg3m", "fg3a"),
         "freeThrowsMade-freeThrowsAttempted": ("ftm", "fta")}
COUNTS = ["fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast", "stl", "blk",
          "tov", "pf", "pts"]
SHARES = (("fgm", "fga", "fg_pct"), ("fg3m", "fg3a", "fg3_pct"), ("ftm", "fta", "ft_pct"))


def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "courtside-signals/0.1"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = resp.read()
    return json.loads(gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data)   # sent either way


# ---------------------------------------------------------------- reading

def _code(team):
    return CODES.get(team["abbreviation"], team["abbreviation"])


def parse_month(payload):
    """A month's scoreboard -> [{event, day, start_utc, status, status_text,
    home, away, scores, ...}], regular season only (no preseason, and not the
    Cup final, which doesn't count)."""
    out = []
    for e in payload.get("events", []):
        comp = e["competitions"][0]
        if e["season"].get("slug") != "regular-season" or comp.get("type", {}).get("abbreviation") != "STD":
            continue
        kind = e["status"]["type"]
        status = STATUS.get(kind["state"], 1)
        if status == FINAL and not kind.get("completed"):
            status = 1                                       # postponed or suspended
        start = pd.Timestamp(e["date"])
        row = {"event": e["id"], "year": e["season"].get("year"), "day": start.tz_convert("America/New_York").strftime("%Y-%m-%d"),
               "start_utc": start.strftime("%Y-%m-%dT%H:%M:%SZ"), "status": status,
               "status_text": kind.get("shortDetail", ""), "arena": comp.get("venue", {}).get("fullName", ""),
               "city": comp.get("venue", {}).get("address", {}).get("city", "")}
        for c in comp["competitors"]:
            side, team = c["homeAway"], c["team"]
            row.update({side: _code(team), f"{side}_city": team.get("location", ""),
                        f"{side}_name": team.get("name", ""), f"{side}_score": int(c.get("score") or 0)})
        out.append(row)
    return out


def _number(text):
    try:
        return int(text)
    except (TypeError, ValueError):
        return 0


def parse_box(payload, game):
    """One finished game -> player-game rows: the games table's columns except
    ids, plus team and espn_id. Raises ValueError if the players' points
    don't add up to the final score (a box score still being filled in)."""
    out = []
    for block in payload["boxscore"].get("players", []):
        me = _code(block["team"])
        home = me == game["home"]
        them = game["away"] if home else game["home"]
        mine, theirs = ((game["home_score"], game["away_score"]) if home else
                        (game["away_score"], game["home_score"]))
        table = block["statistics"][0]
        for a in table["athletes"]:
            if a.get("didNotPlay") or not a.get("stats"):
                continue
            s = dict(zip(table["keys"], a["stats"]))
            row = {"player_name": a["athlete"]["displayName"], "espn_id": int(a["athlete"]["id"]), "team": me,
                   "season_id": f"2{CURRENT_SEASON[:4]}",
                   "game_date": pd.Timestamp(game["day"]).strftime("%b %d, %Y"),
                   "matchup": f"{me} {'vs.' if home else '@'} {them}",
                   "wl": "W" if mine > theirs else "L", "video_available": 0}
            row.update({col: _number(s.get(src)) for src, col in BOX.items()})
            for src, cols in PAIRS.items():
                row.update(zip(cols, map(_number, (s.get(src) or "0-0").split("-"))))
            for made, att, pct in SHARES:
                row[pct] = round(row[made] / row[att], 3) if row[att] else 0.0
            row["min"], row["plus_minus"] = float(row["min"]), float(row["plus_minus"])
            out.append(row)
    if sum(r["pts"] for r in out) != game["home_score"] + game["away_score"] or not out:
        raise ValueError("the box score doesn't add up to the final score")
    return out


def _team_ids():
    from nba_api.stats.static import teams
    return {t["abbreviation"]: t["id"] for t in teams.get_teams()}


def stored(conn):
    """This season's player-games already in the database, with each row's team."""
    try:
        df = pd.read_sql("SELECT * FROM games WHERE season_id = ?", conn, params=[f"2{CURRENT_SEASON[:4]}"])
    except pd.errors.DatabaseError:
        return pd.DataFrame()
    df["team"] = df["matchup"].str[:3]
    df["team_id"] = df["team"].map(_team_ids())
    return df


# ---------------------------------------------------------------- ESPN's ids -> the database's

def match_games(games, sched, have):
    """Give each game its "game_id": the NBA's, by day and teams, from the
    stored schedule or games; a moved game keeps its id from the same pairing's
    nearest open date. Otherwise "002E" and ESPN's id."""
    ids = {}
    if len(have):
        for r in have.drop_duplicates("game_id").itertuples():
            day = pd.to_datetime(r.game_date).strftime("%Y-%m-%d")
            ids[day, frozenset((r.matchup[:3], r.matchup[-3:]))] = r.game_id
    if len(sched):
        for r in sched.itertuples():
            if str(r.game_id).startswith("002"):
                ids.setdefault((r.date_est, frozenset((r.home, r.away))), r.game_id)
    used = set()
    for g in games:
        g["game_id"] = ids.get((g["day"], frozenset((g["home"], g["away"]))))
        used.add(g["game_id"])
    for g in games:
        if g["game_id"] is None:
            pair = frozenset((g["home"], g["away"]))
            open_ = [(abs((pd.Timestamp(day) - pd.Timestamp(g["day"])).days), gid)
                     for (day, teams), gid in ids.items() if teams == pair and gid not in used]
            g["game_id"] = min(open_)[1] if open_ else f"002E{g['event']}"
            used.add(g["game_id"])
    return games


def name_players(conn, rows, have):
    """Fill player_id and the database's own spelling of each name. This
    season's players come first, then active ones, then everyone."""
    from engine import roster
    from engine.discipline import _key
    known = {}
    if len(have):
        for r in have.drop_duplicates(["player_id"], keep="last").itertuples():
            known.setdefault(_key(r.player_name), (int(r.player_id), r.player_name))
    try:
        for pid, name in conn.execute("SELECT player_id, player_name FROM season_totals_all WHERE season = ?",
                                      (CURRENT_SEASON,)):
            known.setdefault(_key(name), (int(pid), name))
    except Exception:
        pass
    for p in sorted(roster.get_players(), key=lambda p: (not p["is_active"], -p["id"])):
        known.setdefault(_key(p["full_name"]), (p["id"], p["full_name"]))
    new = set()
    for r in rows:
        hit = known.get(_key(r["player_name"]))
        if hit is None:
            hit = (TEMP_ID + r["espn_id"], r["player_name"])
            new.add(r["player_name"])
        r["player_id"], r["player_name"] = hit
    if new:
        _say(f"  new to the database: {', '.join(sorted(new))}")
    return rows


def update_schedule(conn, games, sched):
    """Bring the schedule table's dates, status and scores up to date, and add
    games it doesn't have (the Cup's knockout rounds are set in December)."""
    ids = _team_ids()
    rows = pd.DataFrame([{**{k: v for k, v in g.items() if k not in ("event", "day", "year")}, "date_est": g["day"],
                          "label": "", "home_id": ids.get(g["home"]), "away_id": ids.get(g["away"])}
                         for g in games])
    if len(sched):
        labels = dict(zip(sched["game_id"], sched["label"])) if "label" in sched else {}
        rows["label"] = rows["game_id"].map(labels).fillna("")
        rows = pd.concat([sched[~sched["game_id"].isin(rows["game_id"])], rows], ignore_index=True)
        rows = rows[[c for c in sched.columns if c in rows.columns]]
    rows.sort_values(["date_est", "start_utc"]).to_sql("schedule", conn, if_exists="replace", index=False)


# ---------------------------------------------------------------- the other tables

def team_log(players):
    """Player-games -> team-games, in LeagueGameLog's team shape."""
    keys = ["game_id", "team_id", "team", "game_date", "matchup", "wl"]
    t = players.groupby(keys, as_index=False)[COUNTS].sum()
    other = t[["game_id", "team_id", "pts"]].rename(columns={"team_id": "opp_id", "pts": "opp_pts"})
    t = t.merge(other, on="game_id")
    t = t[t["team_id"] != t["opp_id"]].copy()
    t["plus_minus"] = t["pts"] - t["opp_pts"]
    return t.drop(columns=["opp_id", "opp_pts"]).reset_index(drop=True)


def season_stats(players, ages=None, on=None):
    """Player-games -> one row per player, league_stats' columns (without its
    ranks, and the few stats a box score doesn't have)."""
    df = players.assign(day=pd.to_datetime(players["game_date"]))
    df = df.sort_values(["day", "game_id"])
    df["w"] = (df["wl"] == "W").astype(int)
    df["l"] = (df["wl"] == "L").astype(int)
    tens = (df[["pts", "reb", "ast", "stl", "blk"]] >= 10).sum(axis=1)
    df["dd2"], df["td3"] = (tens >= 2).astype(int), (tens >= 3).astype(int)
    g = df.groupby("player_id")
    out = g.agg(player_name=("player_name", "last"), team_id=("team_id", "last"),
                team_abbreviation=("team", "last"), gp=("game_id", "size"))
    sums = ["w", "l", "min", *COUNTS, "plus_minus", "dd2", "td3"]
    out = out.join(g[sums].sum()).reset_index()
    out["w_pct"] = (out["w"] / out["gp"]).round(3)
    for made, att, pct in SHARES:
        out[pct] = (out[made] / out[att]).where(out[att] > 0, 0).round(3)
    out["nickname"] = out["player_name"].str.split().str[0]
    on = on or pd.Timestamp.today()
    born = pd.to_datetime(out["player_id"].map(ages or {}), errors="coerce")
    out["age"] = ((on - born).dt.days // 365.25).astype(float)
    out["season"] = CURRENT_SEASON
    return out


def update_leaders(conn, stats):
    """Move this season's players to their new career totals on the all-time
    boards. Percentages keep their stored values: they need the league's
    attempt minimums."""
    try:
        board = pd.read_sql("SELECT * FROM all_time_leaders", conn)
        totals = pd.read_sql("SELECT * FROM career_totals", conn)
    except pd.errors.DatabaseError:
        return
    now = totals[totals["player_id"].isin(stats["player_id"])]
    out = []
    for stat, rows in board.groupby("stat", sort=False):
        if stat.endswith("_pct") or stat not in now:
            out.append(rows)
            continue
        size = len(rows)
        fresh = now[["player_id", "player_name", stat]].rename(columns={stat: "value"}).dropna()
        have = rows.set_index("player_id")["value"]
        # a career total never goes down; early logs can miss a few of the league's
        fresh["value"] = fresh["value"].clip(lower=fresh["player_id"].map(have).fillna(0)).astype(float)
        fresh["active"] = 1
        merged = pd.concat([rows[~rows["player_id"].isin(fresh["player_id"])], fresh])
        merged = merged.sort_values("value", ascending=False, kind="stable").head(size)
        merged["stat"], merged["rank"] = stat, merged["value"].rank(method="min", ascending=False).astype(int)
        out.append(merged[list(board.columns)])
    pd.concat(out).to_sql("all_time_leaders", conn, if_exists="replace", index=False)


def store(conn, players):
    """Write every table that comes from this season's player-games."""
    from engine import careers, gamelogs, history, team_seasons
    ids = players["player_id"].unique()
    gamelogs._ensure_tables(conn)
    from engine.fetch import CREATE_REFRESH_LOG
    conn.execute(CREATE_REFRESH_LOG)
    gamelogs.store_season(conn, CURRENT_SEASON, players[gamelogs.GAME_COLS])
    gamelogs.rebuild_career_totals(conn, ids)
    teams = team_log(players)
    history.store_season(conn, *history.summarize(CURRENT_SEASON, players.drop(columns=["team_id"]), teams))
    team_seasons.store_season(conn, CURRENT_SEASON, teams)
    try:
        ages = dict(conn.execute("SELECT player_id, birthdate FROM player_bio"))
    except Exception:
        ages = {}
    stats = season_stats(players, ages)
    stats.to_sql("league_stats", conn, if_exists="replace", index=False)
    careers.store_season(conn, CURRENT_SEASON, [
        (CURRENT_SEASON, int(r.player_id), r.player_name, r.team_abbreviation, r.gp, r.min,
         *[float(getattr(r, s)) for s in careers.STATS]) for r in stats.itertuples()])
    update_leaders(conn, stats)
    if conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'wiki_pages'").fetchone():
        from engine import coaches
        coaches.build(conn, progress=lambda *_: None)
    # not marked as today's NBA.com update, so one at home the same day still
    # runs and brings the official log
    conn.execute("UPDATE gamelogs_done SET fetched = '' WHERE season = ?", (CURRENT_SEASON,))
    conn.executemany("DELETE FROM refresh_log WHERE key = ?",
                     [("league",), ("alltime",), ("upcoming",), ("schedule",), (f"history:{CURRENT_SEASON}",)])
    conn.commit()


# ---------------------------------------------------------------- the daily job

def months(today):
    """"202610" ... through next month, within the regular season."""
    y = int(CURRENT_SEASON[:4])
    last = min(today + pd.DateOffset(months=1), pd.Timestamp(y + 1, 4, 30))
    return [p.strftime("%Y%m") for p in pd.period_range(f"{y}-10", last.strftime("%Y-%m"), freq="M")]


def refresh(conn, pause=0.3, today=None):
    """Add finished regular-season games. Returns how many games were new, or
    None if ESPN couldn't be read. A game that can't be read is left out and
    tried again next time (it's still missing from the games table)."""
    if no_network():
        return None
    today = pd.Timestamp(today or pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d"))
    games = []
    for month in months(today):
        payload = with_retries(lambda: _get(MONTH_URL.format(month=month)), f"ESPN schedule {month}")
        if payload is None:
            return None
        games += parse_month(payload)
        time.sleep(pause)
    if not games:
        return None
    have = stored(conn)
    try:
        sched = pd.read_sql("SELECT * FROM schedule", conn)
    except pd.errors.DatabaseError:
        sched = pd.DataFrame()
    match_games(games, sched, have)
    update_schedule(conn, games, sched)

    # a game counts as stored once both teams are: a database filled one player
    # at a time (engine/fetch.py) has games with only him in them
    players = have.groupby("game_id").size() if len(have) else pd.Series(dtype=int)
    known = set(players[players >= FULL_GAME].index)
    since = (today - pd.Timedelta(days=RECHECK_DAYS)).strftime("%Y-%m-%d")
    ids = _team_ids()
    rows, new, missed = [], 0, 0
    for g in games:
        if g["status"] != FINAL or (g["game_id"] in known and g["day"] < since):
            continue
        def read(g=g):
            from engine import box
            payload = _get(BOX_URL.format(event=g["event"]))
            players = parse_box(payload, g)
            try:                # quarters, starters and the rest: nice to have, never in the way
                box.save(conn, g["game_id"], g["event"], payload)
            except Exception as e:
                _say(f"  extras for {g['game_id']}: {e!r}")
            return players
        got = with_retries(read,
                           f"box score {g['away']} @ {g['home']} {g['day']}", attempts=2)
        if not got:
            missed += g["game_id"] not in known
            continue
        for r in got:
            r.update(game_id=g["game_id"], team_id=ids[r["team"]])
        rows += got
        new += g["game_id"] not in known
        time.sleep(pause)
    if missed:
        _say(f"  {missed} finished games couldn't be read; they'll be tried again next time")
    if not rows:
        return None if missed else 0
    fresh = pd.DataFrame(name_players(conn, rows, have)).drop(columns=["espn_id"])
    if len(have):
        fresh = pd.concat([have[~have["game_id"].isin(fresh["game_id"])], fresh], ignore_index=True)
    store(conn, fresh)
    return new
