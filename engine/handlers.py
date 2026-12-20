"""Query handlers for the five intent categories.

Each handler takes a dict of structured params (the LLM intent classifier will
fill these in later) and returns a dict:

    {"category": str, "answer": str, "table": DataFrame | None, "data": dict}

Example:
    follow_query("game_count", {"player": "Luka Doncic", "stat": "pts",
                                "threshold": 30, "opponent": "LAL"})

Intent categories: best_season, game_count, player_averages, league_leaders,
career_stat.
"""

import datetime
import json
import math
import sqlite3
import unicodedata
from pathlib import Path

import numpy as np
import re

import pandas as pd
from nba_api.stats.static import players

from engine.fetch import (birthdate, ensure_all_time_leaders, ensure_league_stats,
                          ensure_player, season_totals)
from engine.vocab import CURRENT_SEASON

DB_PATH = Path(__file__).resolve().parent.parent / "courtside.db"
_FAILED_PATH = Path(__file__).resolve().parent.parent / "failed_queries.jsonl"

failed_queries = []


def _log_failed(category, query, question=None, reason=None):
    """Append to in-memory list and persist to failed_queries.jsonl.

    `question` is the user's words (so the log shows what people asked, not
    just the params it became); `reason` is the handler's error message.
    """
    failed_queries.append((category, query))
    entry = {
        "ts": datetime.datetime.utcnow().isoformat(),
        "category": category,
        "question": question if question is not None else
                    (query if isinstance(query, str) else None),
        "query": query,
    }
    if reason:
        entry["reason"] = reason
    try:
        with open(_FAILED_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
    except OSError:
        pass

# Stats that are summed over games, and percentages computed from them.
# Column names can't be SQL parameters, so every stat is checked against these.
COUNTING_STATS = ["pts", "reb", "ast", "stl", "blk", "tov", "fgm", "fga",
                  "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "pf", "min"]
GAME_ONLY_STATS = ["plus_minus"]
PCT_STATS = {"fg_pct": ("fgm", "fga"),
             "fg3_pct": ("fg3m", "fg3a"),
             "ft_pct": ("ftm", "fta")}

STAT_LABELS = {"pts": "PPG", "reb": "RPG", "ast": "APG", "stl": "SPG",
               "blk": "BPG", "tov": "TOV", "min": "MPG", "fg_pct": "FG%",
               "fg3_pct": "3P%", "ft_pct": "FT%", "fg3m": "3PM", "fg3a": "3PA",
               "plus_minus": "+/-", "ts_pct": "TS%"}


class QueryError(ValueError):
    """Raised when params are missing or invalid, or nothing matches."""


# ---------------------------------------------------------------- helpers

def _connect():
    return sqlite3.connect(DB_PATH)


def _normalize(name):
    stripped = unicodedata.normalize("NFKD", name)
    return "".join(c for c in stripped if not unicodedata.combining(c)).lower().strip()


def _resolve_player(name):
    """Turn a typed name ("luka doncic", "Jokic") into an nba_api player dict.

    Exact full-name matches win; otherwise a unique partial match is used, and
    among several partial matches, active players win.
    """
    if not name:
        raise QueryError("A player name is required.")
    target = _normalize(name)
    from engine import roster
    all_players = roster.get_players()

    exact = [p for p in all_players if _normalize(p["full_name"]) == target]
    if exact:
        return exact[0]

    partial = [p for p in all_players if target in _normalize(p["full_name"])]
    if len(partial) > 1:
        partial = [p for p in partial if p["is_active"]] or partial
    if len(partial) > 1:
        with _connect() as conn:
            seeded = {r[0] for r in conn.execute("SELECT DISTINCT player_id FROM games")}
        partial = [p for p in partial if p["id"] in seeded] or partial
    if len(partial) == 1:
        return partial[0]
    if not partial:
        raise QueryError(f"No player found matching '{name}'.")
    names = ", ".join(p["full_name"] for p in partial[:5])
    raise QueryError(f"'{name}' matches several players: {names}.")


def _check_stat(stat, allowed):
    if stat not in allowed:
        raise QueryError(f"Unknown stat '{stat}'. Choose from: {', '.join(allowed)}.")
    return stat


def _season_label(season_id):
    """'22018' (nba_api season id) -> '2018-19'."""
    year = int(str(season_id)[1:])
    return f"{year}-{str(year + 1)[-2:]}"


def _season_id(label):
    """'2018-19' -> '22018' (regular season)."""
    try:
        return f"2{int(label[:4])}"
    except (TypeError, ValueError):
        raise QueryError(f"Season should look like '2023-24', got '{label}'.")


def _game_filters(params):
    """WHERE clauses shared by the game-log handlers."""
    player = _resolve_player(params.get("player"))
    with _connect() as conn:
        ensure_player(conn, player)
    clauses, args = ["player_id = ?"], [player["id"]]

    if params.get("opponent"):
        # matchup looks like "DAL vs. LAL" (home) or "DAL @ LAL" (away)
        clauses.append("substr(matchup, -3) = ?")
        args.append(params["opponent"].upper())
    if params.get("team"):
        # his own team: games he played for it
        clauses.append("substr(matchup, 1, 3) = ?")
        args.append(params["team"].upper())
    if params.get("season"):
        clauses.append("season_id = ?")
        args.append(_season_id(params["season"]))
    home_away = params.get("home_away")
    if home_away == "home":
        clauses.append("matchup LIKE '% vs. %'")
    elif home_away == "away":
        clauses.append("matchup LIKE '% @ %'")
    elif home_away:
        raise QueryError("home_away should be 'home' or 'away'.")
    if params.get("result"):
        if params["result"] not in ("W", "L"):
            raise QueryError("result should be 'W' or 'L'.")
        clauses.append("wl = ?")
        args.append(params["result"])

    return player, " AND ".join(clauses), args


def _age_window(player, params):
    """(start, end) dates for an age filter, or None: "age" is the year he was
    that age (20th birthday to 21st), "through_age" everything before the next
    birthday ("by 20" = before turning 21)."""
    age, through = params.get("age"), params.get("through_age")
    if age is None and through is None:
        return None
    with _connect() as conn:
        row = conn.execute("SELECT birthdate FROM player_bio WHERE player_id = ?",
                           (player["id"],)).fetchone()
    if not row or not row[0]:
        raise QueryError(f"No birthdate stored for {player['full_name']}, so ages can't be used.")
    born = pd.Timestamp(row[0])
    if age is not None:
        return born + pd.DateOffset(years=int(age)), born + pd.DateOffset(years=int(age) + 1)
    return born, born + pd.DateOffset(years=int(through) + 1)


def _apply_age(df, player, params):
    """Keep the games inside the age window (df needs game_date)."""
    window = _age_window(player, params)
    if window is None:
        return df
    dates = pd.to_datetime(df["game_date"], format="mixed")
    df = df[(dates >= window[0]) & (dates < window[1])]
    if df.empty:
        raise QueryError(f"{player['full_name']} played no NBA games{_describe_filters(params)}.")
    return df


def _apply_dates(df, params):
    """Only games from params["since"] / before params["until"] (ISO dates).
    since = "trade": from his first game with his current team (the date is
    written back into params for the answer's wording)."""
    if not (params.get("since") or params.get("until")) or df.empty:
        return df
    d = pd.to_datetime(df["game_date"], format="mixed")
    if params.get("since") == "trade":
        order = d.sort_values().index
        teams = df.loc[order, "matchup"].str[:3].tolist()
        dates = d.loc[order].tolist()
        start = 0
        for i in range(len(teams) - 1, 0, -1):
            if teams[i - 1] != teams[i]:
                start = i
                break
        if start == 0:
            raise QueryError("He hasn't been traded: every game is with the same team.")
        params["since"] = dates[start].date().isoformat()
        params["_trade_team"] = teams[start]
    keep = pd.Series(True, index=df.index)
    if params.get("since"):
        keep &= d >= pd.Timestamp(params["since"])
    if params.get("until"):
        keep &= d < pd.Timestamp(params["until"])
    return df[keep]


def _date_text(iso):
    d = pd.Timestamp(iso)
    return f"{d.strftime('%b')} {d.day}, {d.year}"


def _describe_filters(params):
    parts = []
    if params.get("_trade_team") and params.get("since"):
        parts.append(f"since joining {params['_trade_team']} ({_date_text(params['since'])})")
    elif params.get("since") and params.get("until"):
        parts.append(f"from {_date_text(params['since'])} to {_date_text(params['until'])}")
    elif params.get("since"):
        parts.append(f"since {_date_text(params['since'])}")
    elif params.get("until"):
        parts.append(f"before {_date_text(params['until'])}")
    if params.get("age") is not None:
        parts.append(f"at age {params['age']}")
    if params.get("through_age") is not None:
        parts.append(f"through age {params['through_age']}")
    if params.get("team"):
        parts.append(f"for {params['team'].upper()}")
    if params.get("opponent"):
        parts.append(f"vs {params['opponent'].upper()}")
    if params.get("season"):
        parts.append(f"in {params['season']}")
    if params.get("home_away"):
        parts.append("at home" if params["home_away"] == "home" else "on the road")
    if params.get("result"):
        parts.append("in wins" if params["result"] == "W" else "in losses")
    return (" " + " ".join(parts)) if parts else ""


def _fmt(stat, value):
    if pd.isna(value):
        return "n/a"
    if stat in PCT_STATS or stat == "ts_pct":
        return f"{value:.1%}"
    return f"{value:.1f}"


def _add_pcts(df):
    for pct, (made, att) in PCT_STATS.items():
        df[pct] = (df[made] / df[att].where(df[att] > 0)).round(3)
    return df


def _apply_minimums(df, minimums):
    """Keep rows meeting every {stat: minimum} in params['min']."""
    for stat, minimum in (minimums or {}).items():
        _check_stat(stat, df.columns.tolist())
        df = df[df[stat] >= minimum]
    return df


# ---------------------------------------------------------------- handlers

def best_season(params):
    """Player's best season by one stat.

    params: player, stat (default "pts"), min ({stat: season total}, e.g.
    {"fg3a": 400}), min_games, ascending (True ranks lowest first, e.g. tov).
    Counting stats are ranked per game; percentages are made / attempted.
    """
    stat = _check_stat(params.get("stat", "pts"), COUNTING_STATS + list(PCT_STATS))
    player, where, args = _game_filters({"player": params.get("player")})

    sums = ", ".join(f"SUM({s}) AS {s}" for s in COUNTING_STATS)
    with _connect() as conn:
        df = pd.read_sql(
            f"SELECT season_id, COUNT(*) AS gp, {sums} FROM games "
            f"WHERE {where} GROUP BY season_id", conn, params=args)
    if df.empty:
        raise QueryError(f"No games in the database for {player['full_name']}.")

    df = _add_pcts(df)
    df = _apply_minimums(df, params.get("min"))
    if params.get("min_games"):
        df = df[df["gp"] >= params["min_games"]]
    if df.empty:
        raise QueryError(f"No {player['full_name']} season meets those minimums.")

    rank_col = stat if stat in PCT_STATS else f"{stat}_pg"
    if stat not in PCT_STATS:
        df[rank_col] = (df[stat] / df["gp"]).round(1)
    df = df.sort_values(rank_col, ascending=bool(params.get("ascending")))
    df.insert(0, "season", df.pop("season_id").map(_season_label))

    best = df.iloc[0]
    label = STAT_LABELS.get(stat, stat.upper())
    minimums = [f"{v}+ {k}" for k, v in (params.get("min") or {}).items()]
    if params.get("min_games"):
        minimums.append(f"{params['min_games']}+ games")
    qualifier = f" (min {', '.join(minimums)})" if minimums else ""
    answer = (f"{player['full_name']}'s best season by {label}{qualifier} was "
              f"{best['season']}: {_fmt(stat, best[rank_col])}")
    if stat in PCT_STATS:
        made, att = PCT_STATS[stat]
        answer += f" ({int(best[made])}/{int(best[att])})"
    answer += f" in {int(best['gp'])} games."

    columns = ["season", "gp", rank_col] + ([*PCT_STATS[stat]] if stat in PCT_STATS else [stat])
    return {"answer": answer,
            "table": df[columns].reset_index(drop=True),
            "data": {"season": best["season"], "value": best[rank_col]}}


def game_count(params):
    """Count a player's games meeting stat thresholds.

    params: player, and either stat + threshold (e.g. "pts", 30) or
    conditions ({"pts": 30, "reb": 10}), each meaning stat >= value.
    Optional filters: opponent (team abbreviation), season, home_away.
    """
    conditions = dict(params.get("conditions") or {})
    if params.get("stat") is not None:
        if params.get("threshold") is None:
            raise QueryError("game_count needs a threshold for the stat.")
        conditions[params["stat"]] = params["threshold"]
    if not conditions:
        raise QueryError("game_count needs a stat and threshold (or conditions).")

    player, where, args = _game_filters(params)
    table = "games"
    if params.get("playoffs"):
        # the playoff logs: same columns, season ids start with 4 ("42015")
        table = "playoff_games"
        args = ["4" + a[1:] if isinstance(a, str) and len(a) == 5 and a.startswith("2") and a.isdigit() else a for a in args]
    base_where, base_args = where, list(args)
    cond_text = _cond_text(conditions)
    conditions, dd = _split_double(conditions)
    for stat, threshold in conditions.items():
        _check_stat(stat, COUNTING_STATS + GAME_ONLY_STATS)
        where += f" AND {stat} >= ?"
        args.append(threshold)
    if dd:
        where += f" AND {DOUBLE_DOUBLE_SQL}"

    shown = list(dict.fromkeys(["pts", "reb", "ast", *conditions,
                                *(["stl", "blk"] if dd else [])]))
    with _connect() as conn:
        df = pd.read_sql(
            f"SELECT game_date, season_id, matchup, wl, {', '.join(shown)} "
            f"FROM {table} WHERE {where} ORDER BY game_date", conn, params=args)
        if _age_window(player, params) is None and not (params.get("since") or params.get("until")):
            total = conn.execute(
                f"SELECT COUNT(*) FROM {table} WHERE {base_where}", base_args).fetchone()[0]
        else:
            every = pd.read_sql(f"SELECT game_date FROM {table} WHERE {base_where}", conn,
                                params=base_args)
            total = len(_apply_dates(_apply_age(every, player, params), params))
            df = _apply_dates(_apply_age(df, player, params), params) if len(df) else df

    df["game_date"] = pd.to_datetime(df["game_date"], format="mixed")
    df = df.sort_values("game_date", ascending=False).reset_index(drop=True)   # latest first
    df["game_date"] = df["game_date"].dt.strftime("%Y-%m-%d")
    df.insert(1, "season", df.pop("season_id").map(_season_label))

    po = " playoff" if params.get("playoffs") else ""
    answer = (f"{player['full_name']} has {len(df)}{po} game{'' if len(df) == 1 else 's'} with {cond_text}"
              f"{_describe_filters(params)} (out of {total}{po} games"
              + (")." if params.get("since") or params.get("until") else " in the database)."))
    return {"answer": answer, "table": df, "data": {"count": len(df), "games": total}}


def player_averages(params):
    """A player's per-game averages, with the matching game log.

    params: player, stats (list, default ["pts", "reb", "ast"]), and optional
    filters opponent, season, home_away.
    """
    stats = params.get("stats") or ["pts", "reb", "ast"]
    for stat in stats:
        _check_stat(stat, COUNTING_STATS + GAME_ONLY_STATS + list(PCT_STATS))
    if params.get("split"):
        return _split_averages(params, stats)

    player, where, args = _game_filters(params)
    cols = COUNTING_STATS + GAME_ONLY_STATS
    with _connect() as conn:
        df = pd.read_sql(
            f"SELECT game_date, season_id, matchup, wl, {', '.join(cols)} "
            f"FROM games WHERE {where}", conn, params=args)
    if df.empty:
        raise QueryError(f"No {player['full_name']} games{_describe_filters(params)} "
                         "in the database.")
    df = _apply_age(df, player, params)
    df = _apply_dates(df, params)
    if df.empty:
        raise QueryError(f"No {player['full_name']} games{_describe_filters(params)}.")

    totals = df[COUNTING_STATS].sum()
    averages = {}
    for stat in stats:
        if stat in PCT_STATS:
            made, att = PCT_STATS[stat]
            averages[stat] = totals[made] / totals[att] if totals[att] else float("nan")
        else:
            averages[stat] = df[stat].mean()

    df["game_date"] = pd.to_datetime(df["game_date"], format="mixed")
    df = df.sort_values("game_date", ascending=False).reset_index(drop=True)   # latest first
    df["game_date"] = df["game_date"].dt.strftime("%Y-%m-%d")
    df.insert(1, "season", df.pop("season_id").map(_season_label))
    shown = [s for s in stats if s not in PCT_STATS] or ["pts"]

    summary = ", ".join(f"{_fmt(s, v)} {STAT_LABELS.get(s, s.upper())}"
                        for s, v in averages.items())
    answer = (f"{player['full_name']}{_describe_filters(params)}: {summary} "
              f"over {len(df)} games.")
    counted = [s for s in stats if s in COUNTING_STATS]
    if params.get("totals") and counted:
        # "how many total points did LeBron score in 2019-20?": the sum, then the average
        sums = ", ".join(f"{int(totals[s]):,} {STAT_WORDS.get(s, s)}" for s in counted)
        answer = f"{player['full_name']} had {sums}{_describe_filters(params)} over {len(df)} games, or {summary}."
    if _age_window(player, params) is not None:
        seasons = sorted(set(df["season"]))
        span = seasons[0] if len(seasons) == 1 else f"{seasons[0]} to {seasons[-1]}"
        answer += (f" That's {span}" + (" (age runs birthday to birthday, so it can split "
                                        "a season)" if params.get("age") is not None and len(seasons) > 1
                                        else "") + ".")
    return {"answer": answer,
            "table": df[["game_date", "season", "matchup", "wl", *shown]],
            "data": {"games": len(df),
                     "averages": {s: round(float(v), 3) for s, v in averages.items()}}}


def _split_averages(params, stats):
    """Averages side by side for two seasons or home vs away.

    params["split"] is {"season": ["2026-27", "2025-26"]} or
    {"home_away": ["home", "away"]}.
    """
    (key, values), = params["split"].items()
    if key not in ("season", "home_away", "result") or len(values) < 2:
        raise QueryError("A split needs two seasons, home and away, or wins and losses.")
    rows, parts, player = [], [], None
    for value in values:
        sub = {k: v for k, v in params.items() if k != "split"}
        sub[key] = value
        try:
            player, df = _player_games(sub)
        except QueryError:
            df = None
        label = (value if key == "season" else "in wins" if value == "W" else "in losses" if value == "L"
                 else "home" if value == "home" else "road")
        if df is None or df.empty:
            parts.append(f"{label}: no games")
            continue
        avg = _averages(df, stats)
        parts.append(f"{label} " + ", ".join(f"{_fmt(s, v)} {STAT_LABELS.get(s, s.upper())}"
                                             for s, v in avg.items()) + f" ({len(df)} games)")
        rows.append({"season" if key == "season" else "games_in" if key == "result" else "where": label,
                     "games": len(df),
                     **{s: round(float(v), 3) for s, v in avg.items()}})
    if not rows:
        raise QueryError("No games for either side of that comparison in the database.")
    name = player["full_name"] if player else params["player"]
    other = {k: v for k, v in params.items() if k not in ("split", key)}
    answer = f"{name}{_describe_filters(other)}: " + "; ".join(parts) + "."
    return {"answer": answer, "table": pd.DataFrame(rows),
            "data": {"split": key, "rows": rows}}


def age(params):
    """How old a player is (or was at the end of his career), from player_bio."""
    player = _resolve_player(params.get("player"))
    with _connect() as conn:
        born = birthdate(conn, player["id"])
    if not born:
        raise QueryError(f"No birthdate for {player['full_name']} in the database.")
    years = int(_years_since(born))
    answer = f"{player['full_name']} is {years} (born {born})."
    return {"answer": answer, "table": None,
            "data": {"age": years, "birthdate": born}}


def _shot_label(params):
    """'turnaround shot', 'mid-range shot', 'end-of-game shot', or 'shot'."""
    words = []
    if params.get("late"):
        words.append("end-of-game")
    if params.get("zone"):
        words.append(params["zone"].replace("mid range", "mid-range")
                     .replace("midrange", "mid-range").rstrip("s"))
    if params.get("action_word"):
        words.append(params["action_word"].rstrip("s"))
    label = " ".join(words) or ""
    return (label + " shot").strip() if not label.endswith(("dunk", "layup", "jumper",
                                                            "floater", "putback", "three",
                                                            " 3")) else label


def _per_shot_phrase(diff):
    if abs(diff) < 0.03:
        return "about the same"
    return f"{abs(diff):.2f} {'more' if diff > 0 else 'fewer'} points per shot"


def shot_value(params):
    """Points per shot for a player's shots, against a league-average shooter
    taking the same shots (league FG% by zone). Optional filters: action
    (piece of ACTION_TYPE, e.g. "Turnaround"), zone (engine.shots.ZONES key),
    late (final 24 seconds of the 4th/OT), season (from 1996-97).
    """
    from engine import shots as S
    player = _resolve_player(params.get("player"))
    season = params.get("season") or CURRENT_SEASON
    if season < S.FIRST_SHOT_SEASON:
        raise QueryError(f"Shot charts start in {S.FIRST_SHOT_SEASON}.")
    with _connect() as conn:
        S.ensure_shots(conn, player["id"], season)
        S.ensure_shot_splits(conn, player["id"], season)
        try:
            shots, _ = S.load(conn, player["id"], season)
        except S.NoShots:
            raise QueryError(f"No {player['full_name']} shot chart for {season} in the database.")
        split_df = S.splits(conn, player["id"], season)

    action, zone, late = params.get("action"), params.get("zone"), params.get("late", False)
    subset = S.filter_shots(shots, action=action, zone=zone, late=late)
    name, label = player["full_name"], _shot_label(params)
    if subset.empty:
        raise QueryError(f"No {label}s for {name} in {season} in the database.")
    sm, overall = S.summary(subset), S.summary(shots)
    filtered = bool(action or zone or late)

    answer = (f"{name} scores {sm['pps']:.2f} points per {label} in {season} "
              f"({sm['fgm']} of {sm['fga']}). A league-average shooter would score "
              f"{sm['xpps']:.2f} from the same spots: "
              f"{_per_shot_phrase(round(sm['pps'], 2) - round(sm['xpps'], 2))}.")
    if filtered:
        answer += f" On all his shots he scores {overall['pps']:.2f}."
    else:
        zones = S.by_zone(shots, min_fga=15)
        if not zones.empty:
            best = zones.sort_values("vs_league", ascending=False).iloc[0]
            answer += (f" Best spot: {best['zone_basic']} ({best['zone_area']}), "
                       f"{best['pps']:.2f} per shot on {best['fga']} shots.")
    if sm["fga"] < 20:
        answer += f" Small sample: {sm['fga']} shots."

    # tough-shot context from the season tracking splits
    if not split_df.empty and (late or (action and action in ("Turnaround", "Fadeaway",
                                                               "Step Back", "Pullup"))):
        def pct(split, rng):
            row = split_df[(split_df["split"] == split) & split_df["range"].str.startswith(rng)]
            return None if row.empty else row.iloc[0]
        tight, very_late = pct("defender", "0-2"), pct("shot_clock", "4-0")
        bits = []
        if very_late is not None:
            bits.append(f"{very_late['fg_pct']:.1%} with 4-0 seconds left on the shot clock "
                        f"({int(very_late['fga'])} shots)")
        if tight is not None:
            bits.append(f"{tight['fg_pct']:.1%} with a defender within 2 feet "
                        f"({int(tight['fga'])} shots)")
        if bits:
            answer += f" This season he shoots {' and '.join(bits)}."

    table = S.by_zone(subset)
    hexes = S.court_hexes(subset)
    chart = None
    if sum(h["fga"] for h in hexes) >= 5:
        chart = {"type": "court", "hexes": hexes, "radius": S.HEX_RADIUS,
                 "title": f"{name}, {label}s, {season}"}
    return {"answer": answer, "table": table,
            "data": {"season": season, "chart": chart,
                     **{k: round(v, 3) if isinstance(v, float) else v for k, v in sm.items()}}}


def big_game(params):
    """How common a stat line is: this season, all-time, and in other eras.

    params: line ({"pts": 46, "reb": 15}, each meaning stat >= value),
    optional player (whose games to point out), season (scope for "most"),
    most (True: which players have the most such games).
    """
    from engine import history as H
    line = {k: v for k, v in (params.get("line") or {}).items() if k in H.STATS}
    if not line:
        raise QueryError("A stat line needs points, rebounds, assists, steals, blocks or threes.")
    with _connect() as conn:
        H.ensure_season(conn, CURRENT_SEASON)
        games, seasons = H.load(conn)
    if games.empty:
        raise QueryError("League history isn't loaded. Run: venv/bin/python seed.py --history")

    hits = H.matches(games, line).sort_values("game_date")
    text = f"{H.line_text({k: f'{v}+' for k, v in line.items()})}"
    n_seasons = len(seasons)
    recorded = seasons
    for stat in line:  # first season with the stat in box scores (blocks: 1973-74)
        recorded = recorded[recorded[f"coverage_{stat}"].fillna(0) > 0]
    first = (recorded if not recorded.empty else seasons)["season"].iloc[0]
    partial = n_seasons < 50
    note = (f" (only {n_seasons} seasons loaded; run seed.py --history for the rest)"
            if partial else "")

    if params.get("most"):
        scope = hits[hits["season"] == params["season"]] if params.get("season") else hits
        where = f"in {params['season']}" if params.get("season") else f"since {first}"
        if scope.empty:
            raise QueryError(f"Nobody has a game with {text} {where}.")
        top = (scope.groupby("player_name").size().sort_values(ascending=False)
               .rename("games").reset_index())
        leader = top.iloc[0]
        answer = (f"{leader['player_name']} has the most games with {text} {where}: "
                  f"{leader['games']} of {len(scope)}.{note}")
        return {"answer": answer, "table": top.head(25),
                "data": {"games": len(scope), "leader": leader["player_name"]}}

    now = hits[hits["season"] == CURRENT_SEASON]
    before = hits[hits["season"] != CURRENT_SEASON]
    who = now["player_name"].value_counts()
    if now.empty:
        this = f"{text} hasn't happened yet this season"
    elif len(who) == 1:
        this = (f"{text} has happened {len(now)} time{'s' if len(now) != 1 else ''} this "
                f"season, all by {who.index[0]}" if len(now) > 1 else
                f"{text} has happened once this season, by {who.index[0]}")
    else:
        this = (f"{text} has happened {len(now)} times this season "
                f"({who.iloc[0]} by {who.index[0]})")
    parts = [this + "."]
    if not before.empty:
        top = before["player_name"].value_counts()
        last = before.iloc[-1]
        lead = (f", {top.iloc[0]} by {top.index[0]}" if top.iloc[0] >= 3 else "")
        when = pd.Timestamp(last["game_date"])
        lead = (f"; {top.index[0]} did it the most, {top.iloc[0]} times" if top.iloc[0] >= 3 else "")
        parts.append(f"Before this season it had happened {len(before):,} times, going back to {first}{lead}. "
                     f"The last time before this season: {last['player_name']}, {when.strftime('%B')} {when.day}, {when.year}.")
        since_2000 = before[before["season"] >= "2000-01"]
        parts.append(f"{len(since_2000):,} of those came after 2000." if len(since_2000) else
                     "None of those came after 2000.")
    else:
        parts.append(f"Never before this season, back to {first}.")

    decades = H.decade_table(games, seasons, line, CURRENT_SEASON)
    if not decades.empty and len(decades) > 1:
        # the earliest decade whose box scores are mostly complete, so its count means something
        full = decades[decades["box_scores"].str.rstrip("%").astype(int) >= 80]
        then = (full if len(full) else decades).iloc[0]
        low = (full if len(full) > 1 else decades).iloc[:-1].sort_values("per_10k_player_games").iloc[0]
        eras = [then] if then["decade"] == low["decade"] else [then, low]
        def then_count(n):
            n = int(n)
            return f"{n:,} game{'' if n == 1 else 's'} that decade reached it"
        bits = [f"in the {e['decade']}, about {e['equivalent']} ({then_count(e['games_meeting_equivalent'])})"
                for e in eras if e["equivalent"] != "n/a"]
        if bits:
            parts.append("Other decades had more or less scoring, rebounding and passing, so the same standout night "
                         "looked different: " + "; ".join(bits) + ".")
    since = seasons[seasons["season"] >= first]
    if any(since[f"coverage_{s}"].min() < 0.9 for s in line):
        parts.append("Older seasons are missing some box scores, so early counts are low.")
    if params.get("player"):
        mine = hits[hits["player_name"] == params["player"]]
        parts.append(f"{params['player']} has {len(mine)} such game{'s' if len(mine) != 1 else ''}"
                     " in his career.")
    answer = " ".join(parts) + note
    rates = H.season_rates(games, seasons, line)
    current = next((r for r in rates if r["season"] == CURRENT_SEASON), None)
    if current and current["team_games"]:
        # a pace from a few games is loose: 90% range for the full-season rate
        lo, hi = H.poisson_range(current["games"])
        k = H.FULL_SEASON_TEAM_GAMES / current["team_games"]
        current["range"] = [round(lo * k, 1), round(hi * k, 1)]
    chart = {"type": "rarity", "line": text, "seasons": rates, "current": CURRENT_SEASON,
             "partial": bool(current and current["team_games"] < 0.95 * H.FULL_SEASON_TEAM_GAMES),
             "eras": [] if decades.empty else
                     [{"decade": d["decade"], "equivalent": d["equivalent"],
                       "games": None if pd.isna(d["games_meeting_equivalent"])
                                else int(d["games_meeting_equivalent"])}
                      for _, d in decades.iterrows() if d["equivalent"] != "n/a"
                      and int(d["box_scores"].rstrip("%")) >= 80]}   # sparse box scores: counts too low
    return {"answer": answer, "table": decades,
            "data": {"chart": chart, "this_season": len(now), "all_time": len(hits),
                     "recent": now[["game_date", "player_name", "matchup", *line]]
                               .to_dict("records")}}


def best_games(params):
    """A player's top single games by one stat ("career high", "most points in a game").

    params: player, stat (default "pts"), limit (default 5), ascending, and
    optional filters opponent, season, home_away. Only covers games in the
    database, which may not be the player's whole career.
    """
    stat = _check_stat(params.get("stat", "pts"), COUNTING_STATS + GAME_ONLY_STATS)
    player, where, args = _game_filters(params)
    shown = list(dict.fromkeys([stat, "pts", "reb", "ast"]))
    order = "ASC" if params.get("ascending") else "DESC"
    limit = int(params.get("limit", 5))

    with _connect() as conn:
        df = pd.read_sql(
            f"SELECT game_date, season_id, matchup, wl, {', '.join(shown)} "
            f"FROM games WHERE {where} ORDER BY {stat} {order}, game_date",
            conn, params=args)
    if df.empty:
        raise QueryError(f"No {player['full_name']} games{_describe_filters(params)} "
                         "in the database.")
    df = _apply_age(df, player, params).reset_index(drop=True)

    first_season = _season_label(df["season_id"].min())
    df.insert(1, "season", df.pop("season_id").map(_season_label))
    df["game_date"] = pd.to_datetime(df["game_date"], format="mixed").dt.strftime("%Y-%m-%d")
    top = df.iloc[0]
    tied = int((df[stat] == top[stat]).sum())

    value = int(top[stat]) if float(top[stat]).is_integer() else top[stat]
    word = "lowest" if params.get("ascending") else "most"
    answer = (f"{player['full_name']}'s {word} {stat} in a game{_describe_filters(params)} "
              f"is {value}, on {top['game_date']} ({top['matchup']})")
    if tied > 1:
        answer += f", tied across {tied} games"
    answer += f". Based on {len(df)} games since {first_season} in the database."
    return {"answer": answer, "table": df.head(limit).reset_index(drop=True),
            "data": {"value": float(top[stat]), "game_date": top["game_date"]}}


def _player_games(params):
    """All of a player's games matching the filters, oldest first, with a
    readable season and date. Returns (player, DataFrame)."""
    player, where, args = _game_filters(params)
    cols = COUNTING_STATS + GAME_ONLY_STATS
    with _connect() as conn:
        df = pd.read_sql(
            f"SELECT game_date, season_id, matchup, wl, {', '.join(cols)} "
            f"FROM games WHERE {where}", conn, params=args)
    if df.empty:
        raise QueryError(f"No {player['full_name']} games{_describe_filters(params)} "
                         "in the database.")
    df = _apply_age(df, player, params)
    df = _apply_dates(df, params)
    if df.empty:
        raise QueryError(f"No {player['full_name']} games{_describe_filters(params)}.")
    df["game_date"] = pd.to_datetime(df["game_date"], format="mixed")
    df = df.sort_values("game_date").reset_index(drop=True)
    df["game_date"] = df["game_date"].dt.strftime("%Y-%m-%d")
    df.insert(1, "season", df.pop("season_id").map(_season_label))
    return player, df


def _averages(df, stats):
    """Per-game averages; percentages are total made / total attempted."""
    out = {}
    for stat in stats:
        if stat in PCT_STATS:
            made, att = PCT_STATS[stat]
            total = df[att].sum()
            out[stat] = df[made].sum() / total if total else float("nan")
        else:
            out[stat] = df[stat].mean()
    return out


DOUBLE_STATS = ["pts", "reb", "ast", "stl", "blk"]
DOUBLE_DOUBLE_SQL = "(" + " + ".join(f"({s} >= 10)" for s in DOUBLE_STATS) + ") >= 2"


def _split_double(conditions):
    """Pop the double_double flag: ({stat: minimum}, wants_double_double)."""
    conditions = dict(conditions)
    return conditions, bool(conditions.pop("double_double", False))


def _conditions(params, required=True):
    """{stat: minimum} from params['conditions'] or stat + threshold."""
    conditions = dict(params.get("conditions") or {})
    if params.get("stat") is not None and params.get("threshold") is not None:
        conditions[params["stat"]] = params["threshold"]
    for stat in conditions:
        if stat != "double_double":
            _check_stat(stat, COUNTING_STATS + GAME_ONLY_STATS)
    if required and not conditions:
        raise QueryError("This needs a stat and threshold, like 30+ points.")
    return conditions


def _matches(df, conditions):
    conditions, dd = _split_double(conditions)
    mask = pd.Series(True, index=df.index)
    for stat, minimum in conditions.items():
        mask &= df[stat] >= minimum
    if dd:
        mask &= sum((df[s] >= 10).astype(int) for s in DOUBLE_STATS) >= 2
    return mask


def _cond_text(conditions):
    conditions, dd = _split_double(conditions)
    words = {"fg3m": "threes", "fg3a": "3-point attempts", "oreb": "offensive rebounds",
             "dreb": "defensive rebounds", "tov": "turnovers"}
    parts = [f"{v}+ {words.get(k, k)}" for k, v in conditions.items()]
    return " and ".join((["a double-double"] if dd else []) + parts)


def compare_players(params):
    """Two or more players' per-game averages side by side.

    params: players (list of names), stats (default ["pts", "reb", "ast"]),
    optional filters opponent, season, home_away (applied to every player).
    """
    names = params.get("players") or []
    if len(names) < 2:
        raise QueryError("Name at least two players to compare.")
    stats = params.get("stats") or ["pts", "reb", "ast"]
    for stat in stats:
        _check_stat(stat, COUNTING_STATS + GAME_ONLY_STATS + list(PCT_STATS))

    rows = []
    for name in names:
        player, df = _player_games({**params, "player": name})
        rows.append({"player": player["full_name"], "gp": len(df),
                     **{s: round(float(v), 3 if s in PCT_STATS else 1)
                        for s, v in _averages(df, stats).items()}})
    table = pd.DataFrame(rows)

    parts = []
    for stat in stats:
        ranked = table.sort_values(stat, ascending=(stat == "tov"))
        values = ", ".join(f"{r['player'].split()[-1]} {_fmt(stat, r[stat])}"
                           for _, r in ranked.iterrows())
        parts.append(f"{STAT_LABELS.get(stat, stat.upper())}: {values}")
    scope = _describe_filters(params).strip() or "career"
    answer = "; ".join(parts) + f" ({scope}, regular season)."
    chart = None
    if scope == "career":
        # career accolades, the same one-line-per-player layout as same-age answers
        with _connect() as conn:
            slices, known = [], None
            for player in (_resolve_player(n) for n in names):
                honors, k = _honors(conn, player)
                slices.append((player["full_name"], honors, player["id"]))
                known = k if known is None else known & k
        chart = _honors_chart(slices, known or set(), [], "in their careers")
    return {"answer": answer, "table": table,
            "data": {"rows": table.to_dict("records"), "chart": chart}}


def _honors_chart(slices, known, focus, scope):
    """The honors chart (web app: one aligned line per player) for
    [(name, honors frame, player id)], or None when nobody has any. Defensive
    honors only when every player has an All-Defensive selection or the
    question asks about them."""
    defensive = any(k in DEFENSIVE for k in focus) or all(
        (h["kind"] == "all_defensive").any() for _, h, _ in slices)
    kinds = [k for k in HONORS if k in known and (defensive or k not in DEFENSIVE)]
    if not kinds or not any(len(h) for _, h, _ in slices):
        return None
    return {"type": "honors", "scope": scope, "kinds": kinds,
            "players": [{"name": name, "id": int(pid),
                         "honors": {k: sorted(int(x[:4]) + 1 for x in h.loc[h["kind"] == k, "season"])
                                    for k in kinds}}
                        for name, h, pid in slices]}


# Honors counted in same-age comparisons, in the order answers list them, with
# the (approximate) date each is decided in a season's end year: All-Star games
# are in mid-February, MVP and All-NBA are announced by June, Finals MVP with
# the title. Championships use each season's last playoff game (champions.py).
# Defensive honors (Defensive Player of the Year, All-Defensive teams) show
# only when they're part of the comparison: every player compared has at least
# one All-Defensive selection in that span (Kobe and Jordan, not Curry and
# LeBron), or the question asks about them.
HONORS = ["title", "mvp", "finals_mvp", "dpoy", "all_nba", "all_defensive", "all_star"]
DEFENSIVE = {"dpoy", "all_defensive"}
HONOR_DATE = {"mvp": "06-01", "finals_mvp": "06-30", "dpoy": "06-01", "all_nba": "06-01",
              "all_defensive": "06-01", "all_star": "02-15"}
HONOR_WORDS = {"title": ("title", "titles"), "mvp": ("MVP", "MVPs"),
               "finals_mvp": ("Finals MVP", "Finals MVPs"),
               "dpoy": ("Defensive Player of the Year", "Defensive Player of the Year awards"),
               "all_nba": ("All-NBA team", "All-NBA teams"),
               "all_defensive": ("All-Defensive team", "All-Defensive teams"),
               "all_star": ("All-Star selection", "All-Star selections")}
HONOR_HEADS = {"title": "Championships", "mvp": "MVPs", "finals_mvp": "Finals MVPs",
               "dpoy": "Defensive Player of the Year awards", "all_nba": "All-NBA teams",
               "all_defensive": "All-Defensive teams", "all_star": "All-Star selections"}


def _honors(conn, player):
    """(DataFrame kind/season/date of a player's titles and awards, set of kinds
    known). A kind is unknown when its table isn't loaded."""
    from engine import awards, champions
    frames, known = [], set()
    titles = champions.player_titles(conn, player["id"])
    if titles is not None:
        known.add("title")
        frames.append(pd.DataFrame({"kind": "title", "season": titles["season"],
                                    "date": pd.to_datetime(titles["final_date"])}))
    won = awards.player_awards(conn, player)
    if won is not None:
        known |= set(HONOR_DATE)
        won = won[won["award"].isin(HONOR_DATE)]
        frames.append(pd.DataFrame({
            "kind": won["award"], "season": won["season"],
            "date": pd.to_datetime([f"{int(x[:4]) + 1}-{HONOR_DATE[k]}"
                                    for x, k in zip(won["season"], won["award"])])}))
    frames = [f for f in frames if len(f)]
    df = pd.concat(frames, ignore_index=True) if frames else \
        pd.DataFrame({"kind": [], "season": [], "date": pd.to_datetime([])})
    return df, known


def _honor_count(n, kind):
    singular, plural = HONOR_WORDS[kind]
    return f"{n} {singular if n == 1 else plural}"


def _honor_years(df, kind):
    """'3 (2000, 2001, 2002)' or 'none'; years only for the rarer honors."""
    hit = df[df["kind"] == kind]
    if hit.empty:
        return "none"
    if kind in ("title", "mvp", "finals_mvp", "dpoy"):
        return f"{len(hit)} ({', '.join(str(int(x[:4]) + 1) for x in sorted(hit['season']))})"
    return str(len(hit))


def compare_at_age(params):
    """Two or more players at the same age, with championships, MVPs, Finals
    MVPs, All-NBA teams and All-Star selections won by then.

    params: players (list of names), stats (default ["pts", "reb", "ast"]),
    age (optional: everything through that age, before the next birthday;
    without it, the age at which the youngest of them last played, about today
    for an active player), exact (with age: only the year each player was that
    age, birthday to birthday: "Curry vs LeBron at 36" is their age-36 seasons),
    honors (kinds the question asks about, from HONORS: the answer leads with
    them; "titles": True still means ["title"]). Honors come back as a trophy
    chart (data.chart, type "honors") rather than a sentence.
    When someone hadn't played an NBA game by that age (Wilt debuted at 23),
    the answer compares them by season number instead: each one's Nth season,
    N being the most seasons the newer player has reached.
    """
    names = params.get("players") or []
    if len(names) < 2:
        raise QueryError("Name at least two players to compare.")
    stats = params.get("stats") or ["pts", "reb", "ast"]
    for stat in stats:
        _check_stat(stat, COUNTING_STATS + GAME_ONLY_STATS + list(PCT_STATS))
    focus = list(params.get("honors") or []) + (["title"] if params.get("titles") else [])
    focus = [k for k in HONORS if k in focus]
    age = params.get("age")
    today = pd.Timestamp.today().normalize()

    players = []
    with _connect() as conn:
        for name in names:
            player, df = _player_games({"player": name})
            row = conn.execute("SELECT birthdate FROM player_bio WHERE player_id = ?",
                               (player["id"],)).fetchone()
            if not row or not row[0]:
                raise QueryError(f"No birthdate stored for {player['full_name']}.")
            honors, known = _honors(conn, player)
            players.append({"player": player, "df": df, "born": pd.Timestamp(row[0]),
                            "dates": pd.to_datetime(df["game_date"]),
                            "honors": honors, "known": known})
    known = set.intersection(*(p["known"] for p in players))
    exact = bool(params.get("exact")) and age is not None
    for p in players:
        p["start"] = pd.Timestamp.min
    if age is not None:
        age = int(age)
        for p in players:
            p["cutoff"] = p["born"] + pd.DateOffset(years=age + 1)
            if exact:
                p["start"] = p["born"] + pd.DateOffset(years=age)
        scope = f"at age {age}" if exact else f"through age {age}"
    else:
        # the youngest age anyone last played at; an active player's is about today
        def last_age(p):
            end = p["dates"].max()
            if p["player"].get("is_active") is not False:
                end = max(end, today)
            return (end - p["born"]).days
        days = min(last_age(p) for p in players)
        for p in players:
            p["cutoff"] = p["born"] + pd.Timedelta(days=days + 1)
        age = int(days // 365.25)
        scope = f"by age {age}"
    stat_label = lambda s: STAT_LABELS.get(s, s.upper())

    def summarize(p, df, view, honors):
        avgs = _averages(df, stats) if len(df) else {s: float("nan") for s in stats}
        out = {"view": view, "player": p["player"]["full_name"], "gp": len(df),
               "seasons": int(df["season"].nunique()),
               **{s: round(float(v), 3 if s in PCT_STATS else 1) for s, v in avgs.items()},
               **{f"total_{s}": int(df[s].sum()) for s in stats if s not in PCT_STATS}}
        for kind in HONORS:
            if kind in known:
                out[kind] = int((honors["kind"] == kind).sum())
        return out

    def honors_lines(slices, scope):
        """The focused lines (one per asked-about honor), and the trophy chart
        for everything (the web app draws it; no sentence lists them)."""
        lead = [f"{HONOR_HEADS[k]} {scope}: " + "; ".join(
                    f"{name} {_honor_years(h, k)}" for name, h, _ in slices) + "."
                for k in focus if k in known]
        # honors are a career's tally, so only for "through" / "by" an age
        chart = None if exact else _honors_chart(slices, known, focus, scope)
        return lead, chart

    rows, bits, unplayed, slices = [], [], [], []
    for p in players:
        inside = (p["dates"] >= p["start"]) & (p["dates"] < p["cutoff"])
        df = p["df"][inside.values]
        h = p["honors"][(p["honors"]["date"] >= p["start"]) & (p["honors"]["date"] < p["cutoff"])]
        slices.append((p["player"]["full_name"], h, p["player"]["id"]))
        r = summarize(p, df, scope, h)
        rows.append(r)
        short = p["cutoff"] > today and p["player"].get("is_active") is not False
        avg = ", ".join(f"{_fmt(s, r[s])} {stat_label(s)}" for s in stats) if len(df) else ""
        if exact:
            if df.empty:
                now = int((today - p["born"]).days // 365.25)
                bits.append(f"{r['player']} " + (f"hasn't turned {age} yet (he's {now})" if now < age
                                                 else f"didn't play at {age}"))
                continue
            seasons = sorted(set(df["season"]))
            span = seasons[0] if len(seasons) == 1 else f"{seasons[0]} and {seasons[-1]}"
            bits.append(f"{r['player']} {'is averaging' if short else 'averaged'} {avg} over "
                        f"{r['gp']} games ({span}{', so far' if short else ''})")
            continue
        if df.empty:
            unplayed.append(p)
            continue
        points = f", {r['total_pts']:,} points" if "total_pts" in r else ""
        if short:
            now = int((today - p["born"]).days // 365.25)
            bits.append(f"{r['player']} is only {now}: {r['gp']:,} games so far ({avg}){points}")
        else:
            bits.append(f"{r['player']} had played {r['gp']:,} games ({avg}){points}")
    for p in unplayed:
        debut = int((p["dates"].min() - p["born"]).days // 365.25)
        bits.append(f"{p['player']['full_name']} hadn't played in the NBA yet (he debuted at {debut})")

    lead, chart = honors_lines(slices, scope)
    parts = lead + [f"{scope[0].upper()}{scope[1:]}, " + "; ".join(bits) + "."]

    if unplayed and params.get("age") is None:
        # compare by season number instead: the newer player's latest season
        n = min(p["df"]["season"].nunique() for p in players)
        nth, through, season_rows, season_slices = [], [], [], []
        for p in players:
            order = list(dict.fromkeys(p["df"]["season"]))
            season = order[n - 1]
            none = p["honors"].iloc[0:0]
            r = summarize(p, p["df"][p["df"]["season"] == season], f"season {n} ({season})", none)
            season_rows.append(r)
            avg = ", ".join(f"{_fmt(s, r[s])} {stat_label(s)}" for s in stats)
            ongoing = season == CURRENT_SEASON
            nth.append(f"{r['player']} {'is averaging' if ongoing else 'averaged'} {avg} "
                       f"({season}{', so far' if ongoing else ''})")
            h = p["honors"][p["honors"]["season"].isin(order[:n])]
            season_slices.append((p["player"]["full_name"], h, p["player"]["id"]))
            through.append(summarize(p, p["df"][p["df"]["season"].isin(order[:n])],
                                     f"first {n} seasons", h))
        rows = season_rows + through + rows
        lead, chart = honors_lines(season_slices, f"in their first {n} seasons")
        late = " and ".join(p["player"]["full_name"] for p in unplayed)
        parts = lead + [f"In their {_ordinal(n)} seasons, " + "; ".join(nth) + ".",
                        f"Compared by season because {late} hadn't played in the NBA {scope}."]
        if "total_pts" in through[0]:
            parts.append(f"Through {n} seasons: " + "; ".join(
                f"{r['player']} {r['total_pts']:,} points in {r['gp']:,} games"
                for r in through) + ".")
    table = pd.DataFrame(rows)
    shown = table.drop(columns=[k for k in HONORS if k in table.columns])  # the trophy chart has them
    return {"answer": " ".join(parts), "table": shown,
            "data": {"age": age, "rows": table.to_dict("records"), "chart": chart}}


def record(params):
    """A player's team win-loss record, optionally in games meeting conditions.

    params: player, optional conditions / stat + threshold ("when he scores
    40+"), and filters opponent, season, home_away.
    """
    conditions = _conditions(params, required=False)
    player, df = _player_games(params)
    if params.get("team") and conditions:
        split = _record_split(player, df, conditions, params)
        if split:
            return split
    df = df[_matches(df, conditions)]
    if df.empty:
        raise QueryError(f"{player['full_name']} has no games with "
                         f"{_cond_text(conditions)}{_describe_filters(params)}.")

    by_season = (df.assign(w=df["wl"].eq("W"), l=df["wl"].eq("L"))
                   .groupby("season", as_index=False)[["w", "l"]].sum())
    by_season["win_pct"] = (by_season["w"] / (by_season["w"] + by_season["l"])).round(3)
    wins, losses = int(by_season["w"].sum()), int(by_season["l"].sum())
    pct = wins / (wins + losses) if wins + losses else float("nan")

    when = f" in games with {_cond_text(conditions)}" if conditions else ""
    answer = (f"{player['full_name']}'s teams are {wins}-{losses} "
              f"({f'{pct:.3f}'.lstrip('0')}){when}"
              f"{_describe_filters(params)}.")
    if params.get("season") and not conditions and not params.get("opponent") and not params.get("home_away"):
        without = _record_without(player, df, params["season"])
        if without:
            answer = without["answer"]
            by_season = without["table"]
    return {"answer": answer, "table": by_season,
            "data": {"wins": wins, "losses": losses, "win_pct": pct}}


_WHEN_VERB = {"pts": "scores {n}+", "reb": "grabs {n}+ rebounds", "ast": "has {n}+ assists",
              "fg3m": "makes {n}+ threes", "fg3a": "takes {n}+ threes", "stl": "has {n}+ steals",
              "blk": "has {n}+ blocks", "tov": "has {n}+ turnovers", "min": "plays {n}+ minutes",
              "fga": "takes {n}+ shots", "fta": "takes {n}+ free throws", "oreb": "grabs {n}+ offensive rebounds"}


def _when_text(conditions):
    """"takes 10+ threes" / "has a triple-double" for a sentence about him."""
    if conditions == {"pts": 10, "reb": 10, "ast": 10}:
        return "has a triple-double"
    c, dd = _split_double(conditions)
    if dd and not c:
        return "has a double-double"
    if len(c) == 1 and not dd:
        (k, v), = c.items()
        if k in _WHEN_VERB:
            return _WHEN_VERB[k].format(n=f"{v:g}")
    return f"has {_cond_text(conditions)}"


def _record_split(player, df, conditions, params):
    """His team's record in games he meets the conditions and in the games he
    played without meeting them: "how much do the Warriors win when Curry takes
    10 threes". Only his games for that team count."""
    from engine import champions
    hit = _matches(df, conditions)
    yes, no = df[hit], df[~hit]
    if yes.empty:
        return None

    def rec(d):
        w, l = int(d["wl"].eq("W").sum()), int(d["wl"].eq("L").sum())
        return w, l, (w / (w + l) if w + l else float("nan"))
    w1, l1, p1 = rec(yes)
    w2, l2, p2 = rec(no)
    team = params["team"].upper()
    with _connect() as conn:
        name = champions.team_name(champions.team_names(conn), team,
                                   params.get("season") or CURRENT_SEASON).split()[-1]
    first = player["full_name"].split()[0]
    last = player["full_name"].split()[-1]
    when = _when_text(conditions)
    pct = lambda p: f"{p:.3f}".lstrip("0") if p == p else "–"
    scope = f" in {params['season']}" if params.get("season") else ""
    answer = (f"The {name} are {w1}-{l1} ({pct(p1)}) when {player['full_name']} {when}{scope}")
    if len(no):
        answer += f" and {w2}-{l2} ({pct(p2)}) when he doesn't."
        if p1 == p1 and p2 == p2:
            gap = p1 - p2
            if abs(gap) < 0.03:
                answer += " It barely changes how often they win."
            else:
                answer += (f" They win {abs(gap) * 100:.0f} percentage points more often when he "
                           f"{'does' if gap > 0 else 'doesn’t'}.")
    else:
        answer += f"; he has done it in every game he's played for them{scope}."
    if len(yes) < 10:
        answer += f" Only {len(yes)} such game{'s' if len(yes) != 1 else ''}, a small sample."

    stats = list(dict.fromkeys([k for k in _split_double(conditions)[0]] + ["pts", "fg3m", "fg3a"]))
    rows = []
    for label, d, (w, l, p) in ((f"{last} {when}", yes, (w1, l1, p1)),
                                (f"Otherwise", no, (w2, l2, p2))):
        if d.empty:
            continue
        row = {"split": label, "gp": len(d), "w": w, "l": l,
               "win_pct": round(p, 3), "margin": round(float(d["plus_minus"].mean()), 1)}
        for st in stats:
            row[st] = round(float(d[st].mean()), 1)
        rows.append(row)
    return {"answer": answer, "table": pd.DataFrame(rows),
            "data": {"wins": w1, "losses": l1, "win_pct": p1,
                     "wins_otherwise": w2, "losses_otherwise": l2}}


def _league_ts(season):
    """The league's true shooting this season (or None), from league_stats."""
    if season != CURRENT_SEASON:
        return None
    with _connect() as conn:
        try:
            r = conn.execute("SELECT SUM(pts), SUM(fga), SUM(fta) FROM league_stats").fetchone()
        except Exception:
            return None
    return r[0] / (2 * (r[1] + 0.44 * r[2])) if r and r[1] else None


def shooting(params):
    """A player's shooting this season: the splits (field goals, threes with
    attempts, free throws, true shooting) against the league and last season,
    and his shot chart: where he shoots and how well from each spot against a
    league-average shooter (shot_value's court).

    params: player, optional season.
    """
    from engine import shots as S
    player = _resolve_player(params.get("player"))
    season = params.get("season") or CURRENT_SEASON
    y = int(season[:4]) - 1
    prev = f"{y}-{str(y + 1)[-2:]}"
    with _connect() as conn:
        now = S.shooting_splits(conn, player["id"], season)
        then = S.shooting_splits(conn, player["id"], prev)
    if not now:
        raise QueryError(f"No {player['full_name']} games in {season}.")
    pct = lambda v: "–" if v is None else f"{v:.1%}"
    first = player["full_name"]
    lg = _league_ts(season)
    parts = [f"{first} is shooting {pct(now['fg_pct'])} from the field, {pct(now['fg3_pct'])} from three "
             f"({now['fg3a']:.1f} attempts a game) and {pct(now['ft_pct'])} at the line in {season}: "
             f"{pct(now['ts_pct'])} true shooting"
             + (f", {'above' if now['ts_pct'] > lg else 'below'} the league's {lg:.1%}" if lg else "") + "."]
    if then and then.get("ts_pct"):
        d = now["ts_pct"] - then["ts_pct"]
        parts.append(f"Last season: {pct(then['ts_pct'])} true shooting, {pct(then['fg3_pct'])} from three on "
                     f"{then['fg3a']:.1f} attempts" + (f" ({'up' if d > 0 else 'down'} {abs(d) * 100:.1f} points)." if abs(d) >= 0.01 else "."))
    chart = None
    try:
        sv = shot_value({"player": first, "season": season})
        chart = (sv.get("data") or {}).get("chart")
        sentences = re.split(r"(?<=\.)\s+(?=[A-Z])", sv["answer"])
        spots = [x for x in sentences if x.startswith(("Best spot", "Worst spot"))]
        for spot in spots:
            # "Mid-Range (Right Side(R))" reads as "Mid-Range (right side)"
            parts.append(re.sub(r"\(([^()]*?)\s*\(\w+\)\)", lambda m: f"({m.group(1).lower()})", spot))
    except Exception:
        pass
    table = pd.DataFrame([{"season": s_, "gp": r["gp"], "fga": r["fga"], "fg_pct": r["fg_pct"], "fg3a": r["fg3a"],
                           "fg3_pct": r["fg3_pct"], "fta": r["fta"], "ft_pct": r["ft_pct"], "ts_pct": r["ts_pct"]}
                          for s_, r in ((season, now), (prev, then)) if r])
    data = {"chart": chart} if chart else {}
    return {"answer": " ".join(parts), "table": table, "data": data}


def playmaking(params):
    """How a player creates for others: assists and turnovers a game, assists
    per turnover, his rank among regulars, against last season, and his
    biggest passing nights.

    params: player, optional season.
    """
    player, df = _player_games(params)
    season = params.get("season") or CURRENT_SEASON
    g = df[df["season"] == season]
    if g.empty:
        raise QueryError(f"No {player['full_name']} games in {season}.")
    y = int(season[:4]) - 1
    prev = df[df["season"] == f"{y}-{str(y + 1)[-2:]}"]
    apg, tpg = g["ast"].mean(), g["tov"].mean()
    ratio = g["ast"].sum() / g["tov"].sum() if g["tov"].sum() else float("inf")
    per36 = g["ast"].sum() / g["min"].sum() * 36 if g["min"].sum() else float("nan")
    rank = None
    if season == CURRENT_SEASON:
        with _connect() as conn:
            lg = pd.read_sql("SELECT player_id, gp, ast FROM league_stats WHERE gp > 0", conn)
        q = lg[lg["gp"] >= 0.5 * lg["gp"].max()].assign(apg=lambda d: d["ast"] / d["gp"])
        rank = int((q["apg"] > apg).sum()) + 1
    first = player["full_name"]
    parts = [f"{first} is averaging {apg:.1f} assists and {tpg:.1f} turnovers a game in {season}"
             + (f" ({_ordinal(rank)} in the league in assists)" if rank and rank <= 30 else "")
             + f": {ratio:.1f} assists per turnover, {per36:.1f} assists per 36 minutes."]
    if len(prev) >= 20:
        papg, pr = prev["ast"].mean(), prev["ast"].sum() / max(1, prev["tov"].sum())
        parts.append(f"Last season: {papg:.1f} assists, {pr:.1f} per turnover"
                     + (f" ({'up' if apg > papg else 'down'} {abs(apg - papg):.1f} a game)." if abs(apg - papg) >= 0.5 else "."))
    best = g.sort_values("ast", ascending=False).head(3)
    parts.append("Most assists this season: " + ", ".join(f"{int(r.ast)} ({r.matchup[-3:]}, {pd.Timestamp(r.game_date).strftime('%b %-d')})"
                                                     for r in best.itertuples()) + ".")
    table = g.sort_values("game_date", ascending=False)[["game_date", "matchup", "wl", "ast", "tov", "pts", "min"]].head(15)
    return {"answer": " ".join(parts), "table": table, "data": {}}


def injuries(params):
    """Which teams have lost the most to absences this season: for each team,
    its regular scorers (10+ points a game, this season or last for someone who
    hasn't played) and the games they've missed, as points a game missing on
    average, plus who is out now (the team's last 3 games or more). Games missed
    for any reason, from box scores.

    params: optional team (that team's list), limit.
    """
    from engine import champions
    y = int(CURRENT_SEASON[:4]) - 1
    prev = f"{y}-{str(y + 1)[-2:]}"
    with _connect() as conn:
        g = pd.read_sql("SELECT player_id, player_name, season_id, game_date, matchup, pts, min FROM games "
                        "WHERE season_id IN (?, ?) AND min > 0", conn, params=["2" + CURRENT_SEASON[:4], "2" + prev[:4]])
        tg = pd.read_sql("SELECT team, game_date FROM team_games WHERE season = ? AND wl IN ('W', 'L')", conn,
                         params=[CURRENT_SEASON])
        names = champions.team_names(conn)
    if g.empty or tg.empty:
        raise QueryError("No games this season yet.")
    g["date"] = pd.to_datetime(g["game_date"], format="mixed")
    tg["date"] = pd.to_datetime(tg["game_date"], format="mixed")
    now_sid = "2" + CURRENT_SEASON[:4]
    sched = {t: d.sort_values("date")["date"].tolist() for t, d in tg.groupby("team")}
    rows = []
    for (pid, name), d in g.groupby(["player_id", "player_name"]):
        d = d.sort_values("date")
        now = d[d["season_id"] == now_sid]
        base = now if len(now) >= 5 else d[d["season_id"] != now_sid]
        if base.empty:
            continue
        ppg = base["pts"].mean()
        if ppg < 10:
            continue
        # someone known only from last season has to have been a regular then
        # (20+ games), and one who hasn't played at all a real scorer (15+ over
        # 40+ games): no roster is stored, so this keeps out players who moved on
        if len(now) < 5 and len(base) < 20:
            continue
        if not len(now) and (len(base) < 40 or ppg < 15):
            continue
        team = (now if len(now) else d)["matchup"].iloc[-1][:3]
        games = sched.get(team)
        if not games:
            continue
        mine = now[now["matchup"].str[:3] == team]
        first = mine["date"].min() if len(mine) and len(now[now["matchup"].str[:3] != team]) else games[0]
        window = [x for x in games if x >= first]
        played = set(mine["date"].dt.normalize())
        missed = [x for x in window if x.normalize() not in played]
        out_now = 0
        for x in reversed(window):
            if x.normalize() in played:
                break
            out_now += 1
        if missed:
            rows.append({"team": team, "player": name, "ppg": ppg, "missed": len(missed), "games": len(window),
                         "out_now": out_now, "lost": ppg * len(missed)})
    if not rows:
        raise QueryError("No absences found.")
    df = pd.DataFrame(rows)
    team_games = {t: len(v) for t, v in sched.items()}
    nick = lambda t: champions.team_name(names, t, CURRENT_SEASON).split()[-1]
    per = (df.groupby("team")["lost"].sum() / pd.Series(team_games)).dropna().sort_values(ascending=False)

    def out_list(t):
        o = df[(df["team"] == t) & (df["out_now"] >= 3)].sort_values("ppg", ascending=False)
        return ", ".join(f"{r.player} ({r.out_now} straight)" for r in o.itertuples())

    def worst(t, n=3):
        o = df[df["team"] == t].sort_values("lost", ascending=False).head(n)
        return ", ".join(f"{r.player} {r.missed} of {r.games}" for r in o.itertuples())

    if params.get("team"):
        t = params["team"].upper()
        if t not in per.index:
            return {"answer": f"The {nick(t)} haven't lost any regular scorers to absences this season.",
                    "table": pd.DataFrame(), "data": {}}
        rank = int(list(per.index).index(t)) + 1
        mine = df[df["team"] == t].sort_values("lost", ascending=False)
        out = out_list(t)
        answer = (f"The {nick(t)} have been missing about {per[t]:.1f} points a game of their scorers' production on average "
                  f"({_ordinal(rank)} most in the league): " + worst(t, 5) + " games missed."
                  + (f" Out now: {out}." if out else " Nobody is out right now."))
        table = mine[["player", "ppg", "missed", "games", "out_now"]].round(1)
        return {"answer": answer, "table": table, "data": {}}
    top = per.head(int(params.get("limit", 8)))
    first_t = top.index[0]
    answer = (f"The {nick(first_t)} have lost the most to absences this season: about {top.iloc[0]:.1f} points a game of their "
              f"scorers' production missing on average ({worst(first_t)} games missed)."
              + (f" Out now: {out_list(first_t)}." if out_list(first_t) else "")
              + " Next: " + "; ".join(f"the {nick(t)} ({v:.1f})" for t, v in top.iloc[1:4].items()) + "."
              + " Games missed for any reason, from box scores; scorers are players averaging 10+ points.")
    table = pd.DataFrame([{"team": nick(t), "pts_missing": round(float(v), 1), "out_now": out_list(t) or "–",
                           "most_missed": worst(t, 2)} for t, v in top.items()])
    chart = {"type": "bars", "unit": "points a game missing", "highlight": 0,
             "items": [{"label": nick(t), "tick": nick(t), "value": round(float(v), 1)} for t, v in top.items()]}
    return {"answer": answer, "table": table, "data": {"chart": chart}}


def team_form(params):
    """How a team is doing lately: its last ten, its current streak, and the
    season's longest win and losing streaks, each against how often a team
    that good has a run that long in a full season (engine/streaks.py).

    params: team, optional season.
    """
    from engine import champions, streaks as S
    team = params.get("team", "").upper()
    season = params.get("season") or CURRENT_SEASON
    with _connect() as conn:
        f = S.team_form(conn, team, season)
        names = champions.team_names(conn)
    if not f:
        raise QueryError(f"No {team} games in {season}.")
    nick = champions.team_name(names, team, season).split()[-1]
    fmt = lambda d: f"{d.strftime('%b')} {d.day}"
    pct = lambda p: f"{p:.0%}" if p >= 0.01 else "under 1%"
    cur = f["current"]
    won = cur["kind"] == "W"
    m10 = f["last10_margin"]
    parts = []
    if cur["length"] >= 2:
        parts.append(f"The {nick} have {'won' if won else 'lost'} {cur['length']} straight (since {fmt(cur['since'])})")
    else:
        parts.append(f"The {nick} {'won' if won else 'lost'} their last game")
    parts[-1] += (f" and are {f['last10'][0]}-{f['last10'][1]} over their last 10, "
                  + (f"outscoring opponents by {m10:.1f} a game" if m10 >= 0 else f"outscored by {-m10:.1f} a game")
                  + f" ({f['margin']:+.1f} for the season)"
                  + ("; they're playing better than their record" if m10 - f["margin"] >= 4 else
                     "; they've been worse than their record lately" if f["margin"] - m10 >= 4 else "") + ".")
    record = f"{f['w']}-{f['l']}"
    bits = []
    for key, word in (("longest_w", "winning"), ("longest_l", "losing")):
        r = f[key]
        if not r or r["length"] < 2:
            continue
        a, b = r["span"]
        line = f"longest {word} streak {r['length']} ({fmt(a)} to {fmt(b)})"
        if r["chance"] < 0.25:
            line += (f", unusual: a team that wins {f['p']:.0%} of its games has a run that long "
                     f"in only {pct(r['chance'])} of seasons")
        else:
            line += f", which {'an' if record[0] == '8' or record.startswith(('11-', '18-')) else 'a'} {record} team has in {pct(r['chance'])} of seasons"
        bits.append(line)
    if bits:
        parts.append(f"This season ({record}): " + "; ".join(bits) + ".")
    if cur["length"] >= 3 and cur["chance"] < 0.25:
        parts.append(f"The current {'win' if won else 'losing'} streak is the rare part: a {record} team has one that "
                     f"long in only {pct(cur['chance'])} of seasons.")
    table = pd.DataFrame([{"split": "Last 10", "record": f"{f['last10'][0]}-{f['last10'][1]}", "margin": round(m10, 1)},
                          {"split": "Season", "record": record, "margin": round(f["margin"], 1)}])
    chart = {"type": "streak", "team": nick, "results": f["results"]}
    return {"answer": " ".join(parts), "table": table, "data": {"chart": chart}}


def breakout(params):
    """A scoring jump explained: points a game against last season split into
    more minutes, more shots per minute and more points per shot; his last ten
    games and biggest nights. Without a player: the league's biggest jumps.

    params: optional player, season.
    """
    from engine import breakout as B
    season = params.get("season") or CURRENT_SEASON
    pct = lambda v: f"{v:.1%}"
    with _connect() as conn:
        if not params.get("player"):
            rows = B.league(conn, season)
            if not rows:
                raise QueryError("Not enough games yet this season to find breakouts.")
            top = rows[0]
            answer = (f"The biggest scoring jump this season: {top['player']}, {top['then']['pts']:.1f} to "
                      f"{top['now']['pts']:.1f} points a game, mostly from {B.main_reason(top['split'])}. Next: "
                      + "; ".join(f"{r['player']} ({r['then']['pts']:.1f} to {r['now']['pts']:.1f}, {B.main_reason(r['split'])})"
                                  for r in rows[1:4]) + ".")
            table = pd.DataFrame([{"player": r["player"], "last_season": round(r["then"]["pts"], 1),
                                   "this_season": round(r["now"]["pts"], 1), "jump": round(r["jump"], 1),
                                   "mostly": B.main_reason(r["split"])} for r in rows])
            return {"answer": answer, "table": table, "data": {}}
        player = _resolve_player(params["player"])
        b = B.player(conn, player["id"], season)
    if not b:
        raise QueryError(f"Not enough {player['full_name']} games to compare.")
    now, then, sp, lbl = b["now"], b["then"], b["split"], b["then_label"]
    first, last = player["full_name"], player["full_name"].split()[-1]
    diff = now["pts"] - then["pts"]
    if abs(diff) < 2:
        head = f"{first} is scoring about what he did {lbl}: {now['pts']:.1f} a game ({then['pts']:.1f})."
    else:
        head = (f"{first} is scoring {now['pts']:.1f} points a game, {'up' if diff > 0 else 'down'} from "
                f"{then['pts']:.1f} {lbl} ({diff:+.1f}).")
    parts = [head]
    if abs(diff) >= 2:
        why = {"volume": f"he takes {now['fga']:.1f} shots a game, {'up' if now['fga'] > then['fga'] else 'down'} from "
                         f"{then['fga']:.1f}, and goes to the line {now['fta']:.1f} times ({then['fta']:.1f})",
               "minutes": f"he plays {now['min']:.1f} minutes a game ({then['min']:.1f})",
               "efficiency": f"he scores {now['pps']:.2f} points per shot ({then['pps']:.2f}), true shooting "
                             f"{pct(now['ts'])} against {pct(then['ts'])}"}
        order = sorted(sp, key=lambda k: -sp[k])
        main = order[0]
        parts.append(f"Mostly {B.main_reason(sp)}: {why[main]}.")
        rest = [k for k in order[1:] if abs(sp[k]) >= 0.15]
        if rest:
            parts.append(" ".join(f"{'Also' if sp[k] > 0 else 'Offsetting a little'}: {why[k]}." for k in rest))
        quiet = [k for k in order[1:] if abs(sp[k]) < 0.15]
        if "efficiency" in quiet:
            parts.append(f"His efficiency hasn't really moved (true shooting {pct(now['ts'])}, {pct(then['ts'])} {lbl}).")
        shares = ", ".join(f"{name} {sp[k]:.0%}" for k, name in
                           (("volume", "more shots per minute"), ("minutes", "more minutes"), ("efficiency", "points per shot")))
        parts.append(f"Of the change: {shares}.")
    l10 = b["last10"]
    if l10 and l10["gp"] >= 10 and abs(l10["pts"] - now["pts"]) >= 2:
        parts.append(f"Over his last 10 games: {l10['pts']:.1f} a game.")
    if b["best"]:
        parts.append("Biggest nights: " + ", ".join(f"{g['pts']} ({g['matchup'][-3:]}, {g['date']})" for g in b["best"]) + ".")
    table = pd.DataFrame([{"split": "This season", "gp": now["gp"], "pts": round(now["pts"], 1), "min": round(now["min"], 1),
                           "fga": round(now["fga"], 1), "fg3a": round(now["fg3a"], 1), "fta": round(now["fta"], 1),
                           "ts_pct": round(now["ts"], 3)},
                          {"split": lbl.capitalize(), "gp": then["gp"], "pts": round(then["pts"], 1), "min": round(then["min"], 1),
                           "fga": round(then["fga"], 1), "fg3a": round(then["fg3a"], 1), "fta": round(then["fta"], 1),
                           "ts_pct": round(then["ts"], 3)}])
    return {"answer": " ".join(parts), "table": table, "data": {"jump": diff, "split": sp}}


# retirements with comebacks, which box scores alone would count as missed
# games: player id -> [(first day out, last day out, what it was)]
RETIREMENTS = {
    893: [("1993-10-06", "1995-03-18", "first retirement, to play baseball"),
          ("1999-01-13", "2001-09-24", "second retirement")],          # Michael Jordan
    77142: [("1991-11-07", "1996-01-29", "retired after his HIV diagnosis")],   # Magic Johnson
}


def availability(params):
    """How often a player has missed his team's games: this season's line
    first, then each season's games played against his team's schedule, the
    longest stretch out and whether he's out now. Games missed for any reason
    (injury, rest, suspension), from box scores.

    params: player.
    """
    from engine import champions
    player, df = _player_games(params)
    df = df.assign(date=pd.to_datetime(df["game_date"]), team=df["matchup"].str[:3])
    with _connect() as conn:
        try:
            tg = pd.read_sql("SELECT season, team, game_date FROM team_games WHERE season IN (%s)"
                             % ",".join("?" * df["season"].nunique()), conn, params=list(df["season"].unique()))
        except Exception as e:
            raise QueryError("Games missed needs every team's schedule. "
                             "Run: venv/bin/python seed.py --teams") from e
        names = champions.team_names(conn)
    tg["date"] = pd.to_datetime(tg["game_date"], format="mixed")
    rows, current_out, now_line = [], None, None
    for season, g in df.groupby("season", sort=True):
        teams = list(dict.fromkeys(g.sort_values("date")["team"]))
        missed_dates, team_total, played = [], 0, 0
        for i, t in enumerate(teams):
            mine = g[g["team"] == t]
            sched = tg[(tg["season"] == season) & (tg["team"] == t)].sort_values("date")
            if sched.empty:
                continue
            lo = sched["date"].min() if i == 0 else mine["date"].min()
            hi = sched["date"].max() if i == len(teams) - 1 else mine["date"].max()
            window = sched[(sched["date"] >= lo) & (sched["date"] <= hi)]
            have = set(mine["date"].dt.normalize())
            out = window[~window["date"].dt.normalize().isin(have)]
            missed_dates += list(out["date"])
            team_total += len(window)
            played += len(mine)
        # longest run of straight team games missed
        best, run, start, best_span = 0, 0, None, None
        sched_all = tg[(tg["season"] == season) & (tg["team"].isin(teams))].sort_values("date")
        missed_set = set(missed_dates)
        for d in sched_all["date"]:
            if d in missed_set:
                run += 1
                start = start or d
                if run > best:
                    best, best_span = run, (start, d)
            else:
                run, start = 0, None
        # every team game in his window, in order: played (1) or missed (0)
        strip_games = []
        for i, t in enumerate(teams):
            mine = g[g["team"] == t]
            sched = tg[(tg["season"] == season) & (tg["team"] == t)].sort_values("date")
            if sched.empty:
                continue
            lo = sched["date"].min() if i == 0 else mine["date"].min()
            hi = sched["date"].max() if i == len(teams) - 1 else mine["date"].max()
            have = set(mine["date"].dt.normalize())
            for dte in sched[(sched["date"] >= lo) & (sched["date"] <= hi)]["date"]:
                strip_games.append([dte.strftime("%b %-d"), int(dte.normalize() in have), dte.date().isoformat()])
        rows.append({"season": season, "team": "/".join(teams), "gp": played, "team_games": team_total,
                     "missed": len(missed_dates), "longest_out": best,
                     "_span": best_span, "_team": teams[-1], "_strip": strip_games})
        if season == CURRENT_SEASON:
            last_team = teams[-1]
            sched = tg[(tg["season"] == season) & (tg["team"] == last_team)]
            after = sched[sched["date"] > g["date"].max()]
            if len(after):
                current_out = (len(after), g["date"].max(), last_team)
            n = len(g)
            now_line = (f"{g['pts'].mean():.1f} points, {g['reb'].mean():.1f} rebounds and "
                        f"{g['ast'].mean():.1f} assists in {n} game{'s' if n != 1 else ''}")
    if not rows:
        raise QueryError(f"No games found for {player['full_name']}.")
    # a whole season missed leaves no games at all: add it, against the team he
    # played for the next season (Haliburton's 2025-26 with Indiana, Durant's
    # 2019-20 with Brooklyn)
    have = {r["season"] for r in rows}
    lab = lambda y: f"{y}-{str(y + 1)[-2:]}"
    first_y, last_y = int(min(have)[:4]), int(max(have)[:4])
    for y in range(first_y + 1, last_y):
        if lab(y) in have:
            continue
        # the team he played for next: a whole season out usually follows an
        # offseason move (Durant signed with Brooklyn, then missed 2019-20)
        nxt = min((r for r in rows if r["season"] > lab(y)), key=lambda r: r["season"])
        t = nxt["team"].split("/")[0]
        with _connect() as conn:
            sched = pd.read_sql("SELECT game_date FROM team_games WHERE season = ? AND team = ?", conn, params=[lab(y), t])
        if sched.empty:
            continue
        dates = sorted(pd.to_datetime(sched["game_date"], format="mixed"))
        rows.append({"season": lab(y), "team": t, "gp": 0, "team_games": len(dates), "missed": len(dates),
                     "longest_out": len(dates), "_span": (dates[0], dates[-1]), "_team": t,
                     "_strip": [[d.strftime("%b %-d"), 0, d.date().isoformat()] for d in dates]})
    # retirements aren't absences: games inside one are marked retired (2) and
    # don't count as missed (box scores can't tell the two apart, so the
    # famous ones are listed in RETIREMENTS)
    windows = RETIREMENTS.get(player["id"], [])
    if windows:
        for r in rows:
            strip = r["_strip"]
            for gm in strip:
                if gm[1] == 0 and any(a <= gm[2] <= b for a, b, _ in windows):
                    gm[1] = 2
            counted = [gm for gm in strip if gm[1] != 2]
            r["team_games"], r["missed"] = len(counted), sum(1 for gm in counted if gm[1] == 0)
            best, run, start, span = 0, 0, None, None
            for gm in counted:
                if gm[1] == 0:
                    run += 1
                    start = start or gm[2]
                    if run > best:
                        best, span = run, (pd.Timestamp(start), pd.Timestamp(gm[2]))
                else:
                    run, start = 0, None
            r["longest_out"], r["_span"] = best, span
            r["retired"] = bool(strip) and not counted
            if r["retired"]:
                r["team"] = "retired"           # he wasn't on anyone's team that season
    table = pd.DataFrame(rows)
    first, last = player["full_name"], player["full_name"].split()[-1]
    nick = lambda t, ssn: champions.team_name(names, t, ssn).split()[-1]
    fmt = lambda d: f"{d.strftime('%b')} {d.day}"
    # the headline is the question asked: games played and missed this season
    parts = []
    cur = table[table["season"] == CURRENT_SEASON]
    if len(cur) and cur.iloc[0]["missed"]:
        r = cur.iloc[0]
        line = (f"{first} has played {r['gp']} of the {nick(r['_team'], CURRENT_SEASON)}' {r['team_games']} "
                f"games this season and missed {r['missed']}")
        if r["longest_out"] >= 3 and r["_span"]:
            line += f", including {r['longest_out']} straight from {fmt(r['_span'][0])} to {fmt(r['_span'][1])}"
        if current_out and current_out[0] >= 2:
            n, since, _ = current_out
            line += f". He hasn't played since {fmt(since)}, {n} games ago"
        parts.append(line + ".")
    elif len(cur):
        r = cur.iloc[0]
        parts.append(f"{first} has played all {r['team_games']} of the "
                     f"{nick(r['_team'], CURRENT_SEASON)}' games this season.")
    past = table[table["season"] != CURRENT_SEASON]
    if "retired" in past:
        past = past[~past["retired"].fillna(False).astype(bool)]
    if len(past):
        total, sched = int(past["missed"].sum()), int(past["team_games"].sum())
        worst = past.loc[past["missed"].idxmax()]
        active = (table["season"] == CURRENT_SEASON).any()
        line = ((f"Before this season he missed" if active else f"{first} missed")
                + f" {total:,} of his teams' {sched:,} games, {total / sched:.0%}" if sched else "")
        whole = past[(past["gp"] == 0) & (past["team_games"] >= 30)]     # a real season, not a few games before a retirement
        if len(whole):
            line += ", including all of " + " and ".join(whole["season"]) + f", {int(whole['missed'].sum())} games"
            worst = past[past["gp"] > 0].loc[lambda d: d["missed"].idxmax()] if (past["gp"] > 0).any() else worst
            if worst["gp"] > 0 and worst["missed"] >= 10:
                line += f"; otherwise the most in {worst['season']}, {worst['missed']} games"
        elif worst["missed"] >= 5:
            span = worst["_span"]
            line += (f"; the most in {worst['season']}, {worst['missed']} games"
                     + (f", including {worst['longest_out']} straight from {fmt(span[0])} to {fmt(span[1])}"
                        if span and worst["longest_out"] >= 5 else ""))
        parts.append(line + ".")
    if now_line:
        parts.append(f"When he plays this season he's averaging {now_line}.")
    if windows:
        ret = "; ".join(f"{label}, {pd.Timestamp(a).strftime('%b %Y')} to {pd.Timestamp(b).strftime('%b %Y')}"
                        for a, b, label in windows)
        parts.append(f"He retired {'twice' if len(windows) == 2 else 'once' if len(windows) == 1 else f'{len(windows)} times'} "
                     f"({ret}); those games don't count as missed.")
    parts.append("Games missed count any reason: injury, rest or suspension.")
    show = table.drop(columns=["_span", "_team", "_strip"] + (["retired"] if "retired" in table else []),
                      errors="ignore").sort_values("season", ascending=False)
    chart = {"type": "availability", "player": first,
             "seasons": [{"season": r["season"], "team": r["team"], "gp": int(r["gp"]), "missed": int(r["missed"]),
                          "retired": bool(r.get("retired")), "games": [gm[:2] for gm in r["_strip"]]}
                         for r in sorted(rows, key=lambda r: r["season"], reverse=True)]}
    return {"answer": " ".join(parts), "table": show,
            "data": {"missed": int(table["missed"].sum()), "current_out": current_out[0] if current_out else 0,
                     "chart": chart}}


def usage(params):
    """How much of the offense runs through a player, and what it costs:
    usage rate (Basketball-Reference), turnovers a game and per 100 plays
    (turnover rate), minutes, each with his rank this season, against his career.

    params: player, optional season (default this season).
    """
    from engine import advanced as ADVM
    player, df = _player_games(params)
    season = params.get("season") or CURRENT_SEASON
    g = df[df["season"] == season]
    if g.empty:
        raise QueryError(f"No {player['full_name']} games in {season}.")
    def tov_rate(d):
        plays = d["fga"].sum() + 0.44 * d["fta"].sum() + d["tov"].sum()
        return d["tov"].sum() / plays if plays else float("nan")
    with _connect() as conn:
        try:
            adv = pd.read_sql("SELECT season, key, usg_pct, mp, g FROM advanced WHERE season = ?", conn, params=[season])
        except pd.errors.DatabaseError:
            adv = pd.DataFrame()
        lg = pd.read_sql("SELECT player_id, gp, min, tov, fga, fta FROM league_stats WHERE gp > 0", conn) \
            if season == CURRENT_SEASON else pd.DataFrame()
    mine_key = ADVM.key(player["full_name"])
    usg = None
    usg_rank = None
    if not adv.empty:
        q = ADVM.qualified(adv) if season != CURRENT_SEASON else adv[adv["g"] >= 0.5 * adv["g"].max()]
        row = adv[adv["key"] == mine_key]
        if len(row) and row["usg_pct"].notna().any():
            usg = float(row["usg_pct"].iloc[0])
            usg_rank = int((q["usg_pct"] > usg).sum()) + 1
    tov_pg, mpg, rate = g["tov"].mean(), g["min"].mean(), tov_rate(g)
    career_rate, career_tov = tov_rate(df), df["tov"].mean()
    rank_txt = lambda r, n: f" ({_ordinal(r)} in the league)" if r and r <= 25 else ""
    tov_rank = None
    if not lg.empty:
        q = lg[lg["gp"] >= 0.5 * lg["gp"].max()].copy()
        q["tpg"] = q["tov"] / q["gp"]
        tov_rank = int((q["tpg"] > tov_pg).sum()) + 1
    first = player["full_name"]
    parts = []
    if usg is not None:
        parts.append(f"{first} uses {usg:.1f}% of his team's plays while he's on the floor{rank_txt(usg_rank, 0)}.")
    parts.append(f"He turns it over {tov_pg:.1f} times a game{rank_txt(tov_rank, 0)}, on {rate:.1%} of the plays he finishes "
                 f"(career: {career_tov:.1f} a game, {career_rate:.1%}), in {mpg:.1f} minutes a night.")
    if usg is not None and usg >= 33:
        parts.append("A usage rate above 33% is the territory of the league's most ball-dominant stars.")
    parts.append("Usage rate is Basketball-Reference's (as of their last update); turnover rate = turnovers / "
                 "(shots + 0.44 × free throws + turnovers).")
    table = pd.DataFrame([{"measure": "Usage rate", "value": None if usg is None else round(usg, 1), "rank": usg_rank},
                          {"measure": "Turnovers a game", "value": round(float(tov_pg), 1), "rank": tov_rank},
                          {"measure": "Turnover rate", "value": round(float(rate) * 100, 1), "rank": None},
                          {"measure": "Minutes a game", "value": round(float(mpg), 1), "rank": None}])
    return {"answer": " ".join(parts), "table": table, "data": {"usg": usg, "tov_rate": rate}}


def _record_without(player, df, season):
    """His current team's record with him and in the games he missed that
    season, with the average margin both ways (team_games, matched by date)."""
    from engine import champions
    team = df["matchup"].iloc[-1][:3]
    mine = df[df["matchup"].str[:3] == team]
    with _connect() as conn:
        try:
            tg = pd.read_sql("SELECT game_date, wl, plus_minus FROM team_games WHERE season = ? AND team = ?",
                             conn, params=[season, team])
        except pd.errors.DatabaseError:
            return None
        name = champions.team_name(champions.team_names(conn), team, season).split()[-1]
    if tg.empty:
        return None
    tg["date"] = pd.to_datetime(tg["game_date"], format="mixed").dt.strftime("%Y-%m-%d")
    played = set(mine["game_date"])
    w_df, wo = tg[tg["date"].isin(played)], tg[~tg["date"].isin(played)]

    def rec(d):
        w, l = int((d["wl"] == "W").sum()), int((d["wl"] == "L").sum())
        return w, l, (f"{w / (w + l):.3f}".lstrip("0") if w + l else "–")
    w1, l1, p1 = rec(w_df)
    so_far = season == CURRENT_SEASON
    first = player["full_name"]
    def edge_of(d):
        m = d["plus_minus"].mean() if len(d) else 0
        return f"outscoring opponents by {m:.1f} a game" if m >= 0 else f"outscored by {-m:.1f} a game"
    edge = edge_of(w_df)
    when = "this season" if so_far else f"in {season}"
    rows = [{"split": f"With {player['full_name'].split()[-1]}", "gp": w1 + l1, "w": w1, "l": l1,
             "win_pct": p1, "margin": round(float(w_df["plus_minus"].mean()), 1) if len(w_df) else None}]
    if len(wo):
        w2, l2, p2 = rec(wo)
        # the headline carries both records; the margins follow
        m2 = wo["plus_minus"].mean()
        missed = (f"they outscored opponents by {m2:.1f} a game" if m2 >= 0
                  else f"they were outscored by {-m2:.1f} a game")
        answer = (f"The {name} are {w1}-{l1} with {first} {when} and {w2}-{l2} without him. "
                  f"With him they're {edge}; in the {len(wo)} game{'s' if len(wo) != 1 else ''} he missed, "
                  f"{missed}.")
        rows.append({"split": f"Without {player['full_name'].split()[-1]}", "gp": w2 + l2, "w": w2, "l": l2,
                     "win_pct": p2, "margin": round(float(wo["plus_minus"].mean()), 1)})
        if len(wo) < 5:
            answer += " A small sample."
    else:
        answer = (f"The {name} are {w1}-{l1} ({p1}) with {first} {when}, {edge}; "
                  f"he hasn't missed a game{' yet' if so_far else ''}.")
    if len(mine) < len(df):
        answer += f" (He also played {len(df) - len(mine)} games for another team.)"
    return {"answer": answer, "table": pd.DataFrame(rows)}


def streak(params):
    """A player's longest run of consecutive games meeting conditions.

    params: player, conditions or stat + threshold, filters opponent, season,
    home_away. Consecutive means games he played, back to back in the database.
    """
    conditions = _conditions(params)
    player, df = _player_games(params)
    hit = _matches(df, conditions)

    run_id = (hit != hit.shift()).cumsum()
    runs = df[hit].groupby(run_id[hit])
    if runs.ngroups == 0:
        return {"answer": f"{player['full_name']} has no games with "
                          f"{_cond_text(conditions)}{_describe_filters(params)} in the database.",
                "table": None, "data": {"longest": 0, "current": 0}}

    longest = max(runs, key=lambda g: len(g[1]))[1]
    current = 0
    for value in reversed(hit.tolist()):
        if not value:
            break
        current += 1

    shown = list(dict.fromkeys(["pts", "reb", "ast", *_split_double(conditions)[0]]))
    answer = (f"{player['full_name']}'s longest streak of games with "
              f"{_cond_text(conditions)}{_describe_filters(params)} is {len(longest)}, "
              f"from {longest['game_date'].iloc[0]} to {longest['game_date'].iloc[-1]}. "
              f"Current streak: {current}.")
    return {"answer": answer,
            "table": longest[["game_date", "season", "matchup", "wl", *shown]].reset_index(drop=True),
            "data": {"longest": len(longest), "current": current}}


def recent_games(params):
    """A player's last N games and his averages over them.

    params: player, n (default 10), stats (default ["pts", "reb", "ast"]),
    filters opponent, season, home_away.
    """
    n = int(params.get("n", 10))
    stats = params.get("stats") or ["pts", "reb", "ast"]
    for stat in stats:
        _check_stat(stat, COUNTING_STATS + GAME_ONLY_STATS + list(PCT_STATS))

    player, df = _player_games(params)
    last = df.tail(n)
    averages = _averages(last, stats)
    summary = ", ".join(f"{_fmt(s, v)} {STAT_LABELS.get(s, s.upper())}"
                        for s, v in averages.items())
    wins = int(last["wl"].eq("W").sum())

    if len(last) == 1:
        g = last.iloc[0]
        line = ", ".join(f"{_fmt(s, v)} {s.upper() if s not in PCT_STATS else STAT_LABELS[s]}"
                         .replace(".0 ", " ") for s, v in averages.items())
        answer = (f"{player['full_name']}'s last game{_describe_filters(params)} "
                  f"({g['game_date']}, {g['matchup']}, {g['wl']}): {line}.")
    else:
        answer = (f"{player['full_name']}'s last {len(last)} games{_describe_filters(params)} "
                  f"({last['game_date'].iloc[0]} to {last['game_date'].iloc[-1]}): {summary}, "
                  f"{wins}-{len(last) - wins} record.")
    shown = [s for s in stats if s not in PCT_STATS] or ["pts"]
    return {"answer": answer,
            "table": last[["game_date", "season", "matchup", "wl", *shown]]
                     .iloc[::-1].reset_index(drop=True),
            "data": {"games": len(last),
                     "averages": {s: round(float(v), 3) for s, v in averages.items()}}}


def league_leaders(params):
    """League leaders this season (league_stats table).

    params: stat (default "pts"), per ("game" default, or "total"),
    min_minutes (minutes per game), min_games (default: half the most games
    anyone has played; 0 turns it off), min ({stat: season total}),
    team (abbreviation), limit (default 10).
    """
    stat = _check_stat(params.get("stat", "pts"),
                       COUNTING_STATS + list(PCT_STATS) + ["plus_minus", "ts_pct"])
    per = params.get("per", "game")
    if per not in ("game", "total"):
        raise QueryError("per should be 'game' or 'total'.")

    with _connect() as conn:
        ensure_league_stats(conn)
        try:
            df = pd.read_sql("SELECT * FROM league_stats", conn)
        except pd.errors.DatabaseError:
            raise QueryError("League stats aren't loaded, and nba_api couldn't be reached.")

    loaded = df["season"].iloc[0] if "season" in df and len(df) else None
    if params.get("season") and loaded and params["season"] != loaded:
        raise QueryError(f"League leaders are only loaded for {loaded}, "
                         f"not {params['season']}.")

    df = df[df["gp"] > 0].copy()
    df["mpg"] = df["min"] / df["gp"]
    if params.get("team"):
        df = df[df["team_abbreviation"] == params["team"].upper()]
    if params.get("min_minutes"):
        df = df[df["mpg"] >= params["min_minutes"]]
    # Unless asked otherwise, require half the games the busiest player has
    # played, so someone with 3 great games doesn't top a per-game list.
    min_games = params.get("min_games")
    if min_games is None and per == "game":
        min_games = math.ceil(df["gp"].max() * 0.5)
    if min_games:
        df = df[df["gp"] >= min_games]
    df = _apply_minimums(df, params.get("min"))
    if df.empty:
        raise QueryError("No players meet those filters.")

    if stat == "ts_pct":
        # true shooting: points / (2 x (FGA + 0.44 x FTA)); 10+ shots a game to rank
        df = df[df["fga"] / df["gp"] >= 10].copy()
        df["ts_pct"] = df["pts"] / (2 * (df["fga"] + 0.44 * df["fta"]))
        value_col = "ts_pct"
    elif stat in PCT_STATS or per == "total":
        value_col = stat
    else:
        value_col = f"{stat}_pg"
        df[value_col] = df[stat] / df["gp"]
    df = df.sort_values(value_col, ascending=bool(params.get("ascending")))
    df = df.head(int(params.get("limit", 10))).reset_index(drop=True)

    table = df[["player_name", "team_abbreviation", "gp", "mpg", value_col]].copy()
    table.insert(0, "rank", range(1, len(table) + 1))
    table["mpg"] = table["mpg"].round(1)
    table[value_col] = table[value_col].round(3 if stat in PCT_STATS or stat == "ts_pct" else 1)

    top = table.iloc[0]
    season = df["season"].iloc[0] if "season" in df else "this season"
    label = STAT_LABELS.get(stat, stat.upper()) if per == "game" else f"total {stat}"
    answer = _leader_sentence(df, table, stat, value_col, label, season)
    if min_games:
        answer += f" Players with {min_games}+ games."
    rest = table.iloc[1:4]
    rest = rest[~rest["player_name"].isin(_tied_with_leader(df, stat, value_col))]
    if len(rest):
        answer += " Next: " + ", ".join(f"{r['player_name']} {_fmt(stat, r[value_col])}"
                                        for _, r in rest.iterrows()) + "."
    board = stat if stat in ("pts", "reb", "ast", "stl", "blk", "fg3m", "oreb", "dreb", "tov", "min",
                             "fg_pct", "fg3_pct", "ft_pct", "plus_minus", "ts_pct") else None
    return {"answer": answer, "table": table,
            "data": {"leader": top["player_name"], "value": float(top[value_col]),
                     "leaders": {"stat": board, "scope": "season", "per": per} if board and not params.get("team") else None}}


def _tied_with_leader(df, stat, value_col):
    """Names after the leader whose value shows the same as his when rounded."""
    shown = df[value_col].map(lambda v: _fmt(stat, v))
    return list(df.loc[(shown == shown.iloc[0]) & (df.index > df.index[0]), "player_name"])


def _leader_sentence(df, table, stat, value_col, label, season):
    """"Trae Young leads in APG in 2026-27 with 8.9." When the next player
    shows the same number, say so: a true tie, or the leader's edge in more
    decimals ("8.94 to Davion Mitchell's 8.91")."""
    top = table.iloc[0]
    name, value = top["player_name"], df[value_col].iloc[0]
    tied = _tied_with_leader(df, stat, value_col)
    if not tied:
        return f"{name} leads in {label} in {season} with {_fmt(stat, top[value_col])}."
    second = df[value_col].iloc[1]
    if abs(value - second) < 1e-9:
        others = " and ".join([name, *tied[:2]])
        return f"{others} are tied for the lead in {label} in {season} at {_fmt(stat, top[value_col])}."
    fine = (lambda v: f"{v:.2%}") if stat in PCT_STATS or stat == "ts_pct" else (lambda v: f"{v:.2f}")
    return (f"{name} leads in {label} in {season} with {fine(value)}, just ahead of "
            f"{tied[0]}'s {fine(second)}.")


def _career_totals(player):
    """Career totals row; fetched from nba_api the first time a player is asked about."""
    with _connect() as conn:
        ensure_player(conn, player)
        try:
            df = pd.read_sql("SELECT * FROM career_totals WHERE player_id = ?",
                             conn, params=[player["id"]])
        except pd.errors.DatabaseError:
            df = pd.DataFrame()
    if df.empty:
        raise QueryError(f"No career stats stored for {player['full_name']}, "
                         "and nba_api couldn't be reached.")
    return df.iloc[0]


def career_stat(params):
    """A player's regular-season career totals and per-game averages.

    params: player, stats (list, default ["pts", "reb", "ast"]) or stat.
    Players not in the database are fetched from nba_api and cached.
    """
    stats = params.get("stats") or ([params["stat"]] if params.get("stat")
                                    else ["pts", "reb", "ast"])
    for stat in stats:
        _check_stat(stat, COUNTING_STATS + list(PCT_STATS))

    player = _resolve_player(params.get("player"))
    if params.get("age") is not None or params.get("through_age") is not None:
        # "career points by 25": sum the games inside the age window
        _, games = _player_games(params)
        row = games[COUNTING_STATS].sum()
        row["gp"] = len(games)
    else:
        row = _career_totals(player)
    gp = int(row["gp"])

    records, parts = [], []
    for stat in stats:
        label = STAT_LABELS.get(stat, stat.upper())
        if stat in PCT_STATS:
            made, att = PCT_STATS[stat]
            value = row[made] / row[att] if row[att] else float("nan")
            records.append({"stat": stat, "total": f"{int(row[made])}/{int(row[att])}",
                            "per_game": None, "pct": round(value, 3)})
            parts.append(f"{_fmt(stat, value)} {label}")
        else:
            per_game = row[stat] / gp if gp else float("nan")
            records.append({"stat": stat, "total": int(row[stat]),
                            "per_game": round(per_game, 1), "pct": None})
            parts.append(f"{int(row[stat]):,} {stat} ({per_game:.1f} per game)")

    answer = (f"{player['full_name']} career{_describe_filters(params)} (regular season, "
              f"{gp:,} games): " + ", ".join(parts) + ".")
    return {"answer": answer, "table": pd.DataFrame(records), "data": {"games": gp}}


# ---------------------------------------------------------------- All-NBA

ALL_NBA_VIEWS = ("age_trend", "oldest", "youngest", "season", "player", "most",
                 "career_length")


def _all_nba_frame(params):
    """All-NBA selections with each player's age on Feb 1 of that season."""
    with _connect() as conn:
        try:
            df = pd.read_sql(
                "SELECT a.season, a.start_year, a.team, a.player_name, a.player_id, "
                "b.birthdate, b.from_year, b.to_year "
                "FROM all_nba a LEFT JOIN player_bio b ON a.player_id = b.player_id", conn)
        except pd.errors.DatabaseError:
            raise QueryError("All-NBA data isn't loaded yet. Run: "
                             "venv/bin/python seed.py --all-nba")

    birth = pd.to_datetime(df["birthdate"], errors="coerce")
    feb1 = pd.to_datetime(df["start_year"].add(1).astype(str) + "-02-01")
    df["age"] = ((feb1 - birth).dt.days / 365.25).round(1)
    df["decade"] = df["start_year"] // 10 * 10

    if params.get("team"):
        df = df[df["team"] == params["team"]]
    if params.get("decade"):
        df = df[df["decade"] == int(params["decade"])]
    if params.get("season"):
        df = df[df["season"] == params["season"]]
    if params.get("player"):
        player = _resolve_player(params["player"])
        df = df[df["player_id"] == player["id"]]
        params = {**params, "_player_name": player["full_name"]}
    if df.empty:
        raise QueryError(f"No All-NBA selections{_all_nba_scope(params)}.")
    return df, params


def _all_nba_scope(params):
    parts = []
    if params.get("team"):
        parts.append(f"on the {params['team']} team")
    if params.get("season"):
        parts.append(f"in {params['season']}")
    if params.get("decade"):
        parts.append(f"in the {params['decade']}s")
    if params.get("_player_name"):
        parts.append(f"for {params['_player_name']}")
    return (" " + " ".join(parts)) if parts else ""


def all_nba(params):
    """All-NBA questions. params: view (one of ALL_NBA_VIEWS), and optional
    team ("1st"/"2nd"/"3rd"), season ("2025-26"), decade (1990), player, limit.
    "superstars" in a question is treated as All-NBA selections.
    """
    view = params.get("view", "age_trend")
    if view not in ALL_NBA_VIEWS:
        raise QueryError(f"Unknown All-NBA view '{view}'.")
    df, params = _all_nba_frame(params)
    scope = _all_nba_scope(params)
    limit = int(params.get("limit", 10))
    lead = "Using All-NBA selections as superstars: " if params.get("superstars") else ""

    if view == "age_trend":
        aged = df.dropna(subset=["age"])
        by_season = aged.groupby("season", as_index=False)["age"].mean()
        by_decade = (aged.groupby("decade")
                     .agg(selections=("age", "size"), avg_age=("age", "mean"))
                     .reset_index())
        by_decade["avg_age"] = by_decade["avg_age"].round(1)
        by_decade.insert(0, "era", by_decade.pop("decade").astype(str) + "s")

        seasons = sorted(aged["season"].unique())
        recent_seasons = seasons[-5:]
        recent = aged[aged["season"].isin(recent_seasons)]["age"].mean()
        before = aged[~aged["season"].isin(recent_seasons)]["age"].mean()
        diff = recent - before
        verdict = ("Yes, a bit older" if diff > 0.4 else
                   "No, younger" if diff < -0.4 else "About the same")
        oldest_era = by_decade.loc[by_decade["avg_age"].idxmax()]
        youngest_era = by_decade.loc[by_decade["avg_age"].idxmin()]

        answer = (f"{lead}{verdict}. Over the last 5 seasons ({recent_seasons[0]} to "
                  f"{recent_seasons[-1]}), All-NBA players{scope} averaged {recent:.1f} "
                  f"years old, vs {before:.1f} in all earlier seasons. The oldest era was "
                  f"the {oldest_era['era']} ({oldest_era['avg_age']:.1f}); the youngest "
                  f"was the {youngest_era['era']} ({youngest_era['avg_age']:.1f}).")
        smooth = by_season["age"].rolling(5, min_periods=1).mean()
        chart = {"x": by_season["season"].tolist(),
                 "y": by_season["age"].round(2).tolist(),
                 "y_smooth": smooth.round(2).tolist(),
                 "y_label": "Average age of All-NBA players",
                 "smooth_label": "5-season average"}
        if params.get("superstars") and not scope.strip():
            # stars in general: every award group, not only All-NBA
            from engine.findings import _age_finding
            with _connect() as conn:
                found = _age_finding(conn)
            if found and found.get("groups"):
                groups = found["groups"]
                far = found["headline"].split(": ", 1)[-1]
                answer = (f"{lead}Only at the far end. On average, All-NBA players over the last 5 "
                          f"seasons ({recent_seasons[0]} to {recent_seasons[-1]}) were {recent:.1f}, "
                          f"vs {before:.1f} in all earlier seasons: inside the range of every era. "
                          f"But {far[0].lower() + far[1:]}")
                table = pd.DataFrame([{"group": g["label"], "now": g["now"], "before": g["before"],
                                       "change": g["diff"], "recent_seasons": g["recent_span"],
                                       "since": g["since"]} for g in groups])
                return {"answer": answer, "table": table,
                        "data": {"recent": recent, "before": before, "story": "stars_age",
                                 "chart": {"type": "multiples", "unit": "avg age", "groups": groups}}}
        return {"answer": answer, "table": by_decade,
                "data": {"recent": recent, "before": before, "chart": chart}}

    if view in ("oldest", "youngest"):
        aged = df.dropna(subset=["age"])
        oldest = view == "oldest"
        # each player once, at their oldest (or youngest) selection
        best = (aged.sort_values("age", ascending=not oldest)
                    .drop_duplicates("player_id").head(limit).reset_index(drop=True))
        table = best[["player_name", "season", "team", "age"]].copy()
        table.insert(0, "rank", range(1, len(table) + 1))
        top = table.iloc[0]
        answer = (f"{lead}The {view} All-NBA selection{scope} was {top['player_name']}, "
                  f"{top['age']:.1f} years old in {top['season']} ({top['team']} team).")
        return {"answer": answer, "table": table, "data": {}}

    if view == "season":
        season = df.sort_values("age", ascending=False)
        table = season[["player_name", "team", "age"]].reset_index(drop=True)
        aged = season.dropna(subset=["age"])
        answer = (f"The All-NBA teams{scope} averaged {aged['age'].mean():.1f} years old. "
                  f"Oldest: {aged.iloc[0]['player_name']} ({aged.iloc[0]['age']:.1f}); "
                  f"youngest: {aged.iloc[-1]['player_name']} ({aged.iloc[-1]['age']:.1f}).")
        return {"answer": answer, "table": table, "data": {}}

    if view == "player":
        counts = df["team"].value_counts()
        by_team = ", ".join(f"{counts[t]} {label}" for t, label in
                            (("1st", "first team"), ("2nd", "second"), ("3rd", "third"))
                            if t in counts)
        first, last = df["season"].min(), df["season"].max()
        name = params["_player_name"]
        answer = (f"{name} has {len(df)} All-NBA selection{'s' if len(df) != 1 else ''}"
                  f" ({by_team}), from {first} to {last}.")
        table = df.sort_values("season")[["season", "team", "age"]].reset_index(drop=True)
        return {"answer": answer, "table": table, "data": {"count": len(df)}}

    if view == "most":
        counts = (df.assign(first=df["team"].eq("1st"))
                    .groupby("player_name", as_index=False)
                    .agg(selections=("team", "size"), first_team=("first", "sum"),
                         first_season=("season", "min"), last_season=("season", "max"))
                    .sort_values(["selections", "first_team"], ascending=False)
                    .head(limit).reset_index(drop=True))
        counts.insert(0, "rank", range(1, len(counts) + 1))
        top = counts.iloc[0]
        answer = (f"{top['player_name']} has the most All-NBA selections{scope}: "
                  f"{top['selections']} ({top['first_team']} first team).")
        return {"answer": answer, "table": counts, "data": {}}

    # career_length: retired players only, grouped by the decade of their first selection
    start_now = int(CURRENT_SEASON[:4])
    first = (df.dropna(subset=["from_year", "to_year"])
               .sort_values("start_year").drop_duplicates("player_id"))
    retired = first[first["to_year"] < start_now - 1].copy()
    retired["seasons"] = retired["to_year"] - retired["from_year"] + 1
    by_decade = (retired.groupby("decade")
                 .agg(players=("seasons", "size"), avg_seasons=("seasons", "mean"))
                 .reset_index())
    by_decade["avg_seasons"] = by_decade["avg_seasons"].round(1)
    by_decade.insert(0, "first_all_nba", by_decade.pop("decade").astype(str) + "s")
    longest = by_decade.loc[by_decade["avg_seasons"].idxmax()]
    shortest = by_decade.loc[by_decade["avg_seasons"].idxmin()]
    answer = (f"{lead}Retired All-NBA players{scope} played {retired['seasons'].mean():.1f} "
              f"seasons on average. Careers were longest for players first named in the "
              f"{longest['first_all_nba']} ({longest['avg_seasons']:.1f}) and shortest for the "
              f"{shortest['first_all_nba']} ({shortest['avg_seasons']:.1f}). Players still "
              f"active are left out, so recent decades only count finished careers.")
    chart = {"x": by_decade["first_all_nba"].tolist(),
             "y": by_decade["avg_seasons"].tolist(),
             "y_label": "Average career length (seasons)", "type": "bar"}
    return {"answer": answer, "table": by_decade, "data": {"chart": chart}}


# ---------------------------------------------------------------- all-time leaders

STAT_WORDS = {"pts": "points", "reb": "rebounds", "ast": "assists", "stl": "steals",
              "blk": "blocks", "tov": "turnovers", "fgm": "field goals", "fga": "field goal attempts",
              "fg3m": "3-pointers", "fg3a": "3-point attempts", "ftm": "free throws",
              "fta": "free throw attempts", "oreb": "offensive rebounds",
              "dreb": "defensive rebounds", "pf": "fouls", "gp": "games",
              "fg_pct": "field goal percentage", "fg3_pct": "3-point percentage",
              "ft_pct": "free throw percentage"}


def _years_since(born):
    return (pd.Timestamp.today() - pd.Timestamp(born)).days / 365.25 if born else None


def _recent_pace(totals, stat):
    """Average per season over the last 3 complete regular seasons."""
    if totals is None or totals.empty or stat not in totals:
        return None
    done = totals[totals["season"] != CURRENT_SEASON]
    last = done.tail(3)
    return float(last[stat].mean()) if len(last) else None


def _round_games(n):
    return f"{round(n, -1):,.0f}" if n >= 100 else f"{round(n):.0f}"


def _career_standing(stat, player_id):
    """His career total, all-time rank, games, rate a game, and whether he's
    playing this season, from every player's season totals (this season from
    league_stats when it's further along). None if the stat isn't stored."""
    with _connect() as conn:
        try:
            tot = pd.read_sql("SELECT player_id, season, gp, " + stat + " AS v FROM season_totals_all", conn)
        except (pd.errors.DatabaseError, Exception):
            return None
        try:
            cur = pd.read_sql("SELECT player_id, gp, " + stat + " AS v FROM league_stats", conn)
        except (pd.errors.DatabaseError, Exception):
            cur = pd.DataFrame(columns=["player_id", "gp", "v"])
    if tot.empty or player_id not in set(tot["player_id"]):
        return None
    # this season: whichever source has more games for each player
    now = pd.concat([tot[tot["season"] == CURRENT_SEASON][["player_id", "gp", "v"]], cur])
    best = now.sort_values("gp").groupby("player_id").last()
    past = tot[tot["season"] != CURRENT_SEASON].groupby("player_id")[["gp", "v"]].sum()
    career = past.add(best, fill_value=0)
    if player_id not in career.index:
        return None
    me = career.loc[player_id]
    rank = int((career["v"] > me["v"]).sum()) + 1
    return {"total": float(me["v"]), "gp": float(me["gp"]), "rank": rank,
            "per_game": float(me["v"] / me["gp"]) if me["gp"] else 0.0,
            "active": player_id in best.index and float(best.loc[player_id, "gp"]) > 0}


def all_time(params):
    """All-time career leaders (regular season, top 25 from nba_api).

    params: stat (default "pts"), player (where does he rank), chase (True for
    "will anyone beat X's record?": projects active players' paths to #1), limit.
    """
    stat = _check_stat(params.get("stat", "pts"), list(STAT_WORDS))
    words = STAT_WORDS[stat]
    with _connect() as conn:
        ensure_all_time_leaders(conn)
        try:
            board = pd.read_sql("SELECT * FROM all_time_leaders WHERE stat = ? ORDER BY rank",
                                conn, params=[stat])
        except pd.errors.DatabaseError:
            board = pd.DataFrame()
    if board.empty:
        raise QueryError("All-time leaders aren't loaded, and nba_api couldn't be reached.")

    is_pct = stat in PCT_STATS
    fmt = (lambda v: f"{v:.1%}") if is_pct else (lambda v: f"{int(v):,}")
    holder = board.iloc[0]
    table = board[["rank", "player_name", "value", "active"]].copy()
    # the web table bolds active players' names and hides this column
    table["active"] = table["active"].astype(bool)
    table = table.rename(columns={"value": stat})

    if params.get("player"):
        player = _resolve_player(params["player"])
        row = board[board["player_id"] == player["id"]]
        if row.empty:
            last = board.iloc[-1]
            me = None if is_pct else _career_standing(stat, player["id"])
            if not me:
                answer = (f"{player['full_name']} isn't in the all-time top 25 in {words}; "
                          f"#25 is {last['player_name']} with {fmt(last['value'])}.")
            else:
                gap = float(last["value"]) - me["total"]
                answer = (f"{player['full_name']} has {fmt(me['total'])} career {words}, "
                          f"#{me['rank']} all-time and {fmt(gap)} short of #25, "
                          f"{last['player_name']} ({fmt(last['value'])}).")
                if me["active"] and me["per_game"] > 0:
                    games = gap / me["per_game"]
                    seasons = games / 70
                    answer += (f" At his career rate of {me['per_game']:.1f} a game, that's about "
                               f"{_round_games(games)} more games"
                               + (f", roughly {seasons:.0f} season{'s' if round(seasons) != 1 else ''} "
                                  f"at 70 games a year." if seasons >= 1.5 else "."))
                table = pd.concat([table.head(int(params.get("limit", 25))), pd.DataFrame([{
                    "rank": me["rank"], "player_name": player["full_name"],
                    stat: int(me["total"]), "active": bool(me["active"])}])], ignore_index=True)
                return {"answer": answer, "table": table, "data": {}}
        else:
            r = row.iloc[0]
            answer = (f"{player['full_name']} ranks #{int(r['rank'])} all-time in {words} "
                      f"with {fmt(r['value'])}.")
            if int(r["rank"]) > 1:
                answer += f" #1 is {holder['player_name']} with {fmt(holder['value'])}."
        return {"answer": answer, "table": table.head(int(params.get("limit", 25))), "data": {}}

    if not params.get("chase") or is_pct:
        answer = (f"{holder['player_name']} is the all-time leader in {words} "
                  f"with {fmt(holder['value'])}. Next: "
                  + "; ".join(f"{r['player_name']} {fmt(r['value'])}" for _, r in board.iloc[1:4].iterrows()) + ".")
        return {"answer": answer, "table": table.head(int(params.get("limit", 10))),
                "data": {"leaders": {"stat": stat, "scope": "career", "per": "total"}}}

    # a named challenger ("what are the odds Wemby beats LeBron's record?")
    for name in params.get("players") or []:
        player = _resolve_player(name)
        if player["id"] != int(holder["player_id"]):
            return _player_record_odds(stat, words, board, fmt, player)

    if params.get("horizon"):
        return _record_horizon(stat, words, board, fmt)

    # "Will anyone beat the record?": every active player's chance, from careers like his
    try:
        return _chase_field(stat, words, board, fmt)
    except QueryError:
        return _chase_board(stat, words, board, fmt)


def _chase_board(stat, words, board, fmt):
    """Fallback without career data: top-25 challengers at their recent pace."""
    holder = board.iloc[0]
    record = float(holder["value"])
    holder_pace = 0.0
    if holder["active"]:
        holder_pace = _recent_pace(season_totals(int(holder["player_id"])), stat) or 0.0
    challengers = board[(board["active"].astype(bool)) & (board["rank"] > 1)].head(6)

    rows = []
    with _connect() as conn:
        for _, c in challengers.iterrows():
            pace = _recent_pace(season_totals(int(c["player_id"])), stat)
            age = _years_since(birthdate(conn, int(c["player_id"])))
            gap = record - c["value"]
            # seasons to pass today's mark; the holder may keep adding to it
            seasons = gap / pace if pace else None
            rows.append({"rank": int(c["rank"]), "player_name": c["player_name"],
                         stat: int(c["value"]), "behind": int(gap),
                         "per_season": round(pace) if pace else None,
                         "age": round(age, 1) if age else None,
                         "seasons_needed": round(seasons, 1) if seasons else None,
                         "age_at_record": round(age + seasons, 1) if seasons and age else None})
    chase = pd.DataFrame(rows)
    if not chase.empty:   # nobody passes a record at 55
        chase = chase[chase["age_at_record"].isna() | (chase["age_at_record"] <= 42)]
    if chase.empty:
        raise QueryError(f"No active players in the all-time top 25 in {words}.")

    able = chase.dropna(subset=["seasons_needed"]).sort_values("seasons_needed")
    moving = (f" and is still adding about {holder_pace:,.0f} a season, so the real target "
              f"will be higher" if holder["active"] and holder_pace else "")
    lead = (f"{holder['player_name']} holds the record with {fmt(record)} {words}{moving}.")
    if able.empty:
        answer = (f"Unlikely. {lead} No active player in the all-time top 25 has a recent "
                  f"pace to project from.")
    else:
        best = able.iloc[0]
        years, age_at = best["seasons_needed"], best["age_at_record"]
        verdict = ("Likely" if years <= 3 and (age_at or 0) <= 38 else
                   "Possibly" if years <= 6 and (age_at or 0) <= 39 else "Unlikely")
        answer = (f"{verdict}. {lead} The closest challenger on pace is {best['player_name']} "
                  f"({best[stat]:,}, {best['behind']:,} behind), averaging about "
                  f"{best['per_season']:,} {words} a season over his last 3 seasons. "
                  f"At that pace he'd pass today's mark in about {years:.1f} seasons")
        answer += f" and would be about {age_at:.0f}." if age_at else "."
    answer += " Only players already in the all-time top 25 are considered."
    return {"answer": answer, "table": chase, "data": {"record": record}}


def chase_candidates(totals, seasons, births, stat, holder, n_candidates=10):
    """The active players likeliest to pass a career record: the top
    n_candidates by rough ceiling (total so far plus recent rate times years
    left before 37), each with the comparable-careers chance from
    record_horizon.player_odds. Returns (rows, target), target being the
    holder's projected final total when he's still playing."""
    from engine import record_horizon as RH
    record = float(holder["value"])
    latest = totals["season"].max()
    recent = totals[totals["season"] >= f"{int(latest[:4]) - 2}"]
    active_ids = set(totals.loc[totals["season"] == latest, "player_id"])
    now_year = int(latest[:4]) + 1
    # rough ceiling: career so far + average of the last 3 seasons for each year left before 37
    careers = totals.groupby("player_id")[stat].sum()
    rates = (recent[recent["player_id"].isin(active_ids)]
             .groupby(["player_id", "season"])[stat].sum().groupby("player_id").mean())
    rows = []
    for pid, rate in rates.items():
        if pid == int(holder["player_id"]):
            continue
        age = now_year - births[pid] if pid in births else None
        left = max(0.0, 37 - age) if age else 8.0
        rows.append((careers[pid] + rate * left, pid))
    picks = [pid for _, pid in sorted(rows, reverse=True)[:n_candidates]]
    if not picks:
        return [], record
    out, target = [], record
    for pid in picks:
        try:
            o = RH.player_odds(totals, seasons, stat, record, pid,
                               holder_id=int(holder["player_id"]), births=births)
        except ValueError:
            continue
        if not o["active"]:
            continue
        target = max(target, o["target_median"])
        chance = o["p_pass"] if o["p_pass"] >= 0.01 else max(o["p_pass"], o["p_smooth"])
        age = now_year - births[pid] if pid in births else None
        out.append({"player": o["name"], "player_id": int(pid), "age": round(age, 1) if age else None,
                    stat: round(o["total"]),
                    "projected_final": round(o["final_median"]),
                    "top_10pct_final": round(o["final_p90"]), "chance": chance})
    return out, target


def _chase_field(stat, words, board, fmt, n_candidates=10):
    """Will anyone playing today pass the record? The holder's projected final
    total is the target (he may still be adding to it), and each candidate gets
    the comparable-careers chance from record_horizon.player_odds. Candidates
    are the active players with the highest rough ceiling (total so far plus
    recent rate times years left before 37), so young players count too."""
    holder = board.iloc[0]
    record = float(holder["value"])
    totals, seasons, births = _career_inputs()
    out, target = chase_candidates(totals, seasons, births, stat, holder, n_candidates)
    if not out:
        raise QueryError("No active players to project.")
    chase = pd.DataFrame(out).sort_values("chance", ascending=False).reset_index(drop=True)
    anyone = 1 - float(np.prod(1 - chase["chance"].to_numpy()))
    best = chase.iloc[0]
    verdict = "Likely" if anyone >= 0.6 else "Possibly" if anyone >= 0.25 else "Unlikely"
    moving = (f" He's still playing; careers like his end around {fmt(target)}, so that's the real "
              f"target." if holder["active"] and target > record + 1 else
              " He's still playing, so the target can still rise." if holder["active"] else "")
    odds = f"about a {anyone:.0%} chance" if anyone >= 0.01 else f"a chance {_odds_text(anyone)}"
    answer = (f"{verdict}: {odds} that someone playing today passes it. {holder['player_name']} holds the record with "
              f"{fmt(record)} {words}.{moving} The best placed is {best['player']}"
              + (f" ({best['age']:.0f})" if best["age"] else "")
              + f", at {_odds_text(best['chance'])}: careers like his so far end around "
              f"{fmt(best['projected_final'])} (1 in 10 reach {fmt(best['top_10pct_final'])}). "
              f"Each chance comes from the {chase.shape[0]} active players with the highest ceilings, "
              f"compared with finished careers that started the same way.")
    chase["chance"] = chase["chance"].map(_odds_text)
    method = [
        {"title": "Set the target",
         "text": (f"{holder['player_name']}'s {fmt(record)} {words}"
                  + (f", or his projected final total if he's still playing (median about {fmt(target)})."
                     if holder["active"] else "."))},
        {"title": "Pick the challengers",
         "text": ("Every active player gets a rough ceiling: his total so far plus his average over the "
                  "last 3 seasons for each year until age 37. The top "
                  f"{chase.shape[0]} by that ceiling are projected, so young players are included.")},
        {"title": "Project each career from comparables",
         "text": ("Each challenger's seasons so far (in today's league terms) are matched to the 30 "
                  "finished careers that started most like his; their remaining seasons, scaled to his "
                  "level, give 4,000 possible finishes. His chance is the share that pass the target.")},
        {"title": "Combine",
         "text": ("The chance that at least one passes it treats the challengers as independent: "
                  "1 minus the product of each one's chance of falling short. Players not yet in the "
                  "league aren't counted here; the Projections tab covers them.")},
    ]
    return {"answer": answer, "table": chase, "data": {"record": record, "method": method,
                                                       "anyone": anyone,
                                                       "holder": holder["player_name"]}}


def _career_inputs():
    from engine import careers
    from engine import history as H
    with _connect() as conn:
        totals = careers.load(conn)
        _, seasons = H.load(conn)
        births = careers.births(conn)
    if totals.empty or seasons.empty:
        raise QueryError("This needs every player's season totals and league history. Run: "
                         "venv/bin/python seed.py --history and venv/bin/python seed.py --careers")
    return totals, seasons, births


def _odds_text(p):
    if p >= 0.01:
        return f"about {p:.0%}"
    if p >= 0.001:
        return f"under 1% (about 1 in {round(1 / p, -1 if p > 0.004 else -2):,.0f})"
    return "well under 1 in 1,000"


def _player_record_odds(stat, words, board, fmt, player):
    """One named player's chance of passing the record, from careers like his so far."""
    from engine import record_horizon as RH
    holder = board.iloc[0]
    totals, seasons, births = _career_inputs()
    try:
        o = RH.player_odds(totals, seasons, stat, float(holder["value"]), player["id"],
                           holder_id=int(holder["player_id"]), births=births)
    except ValueError:
        raise QueryError(f"No season totals loaded for {player['full_name']}.")
    name, record = player["full_name"], f"{holder['player_name']}'s {fmt(holder['value'])} {words}"
    if not o["active"]:
        return {"answer": f"{name} has retired with {fmt(o['total'])} {words}, short of {record}.",
                "table": pd.DataFrame(), "data": {}}
    # the simulated rate when comparables reach it, else the smooth tail estimate
    p = o["p_pass"] if o["p_pass"] >= 0.01 else max(o["p_pass"], o["p_smooth"])
    seasons_in = o["seasons"]
    answer = (f"{name}'s chance of passing {record}: {_odds_text(p)}. "
              f"Through last season ({seasons_in} season{'s' if seasons_in != 1 else ''}) he had "
              f"{fmt(o['total'])}; "
              f"careers like his so far end at about {fmt(o['final_median'])} "
              f"(1 in 10 reach {fmt(o['final_p90'])}).")
    if o["holder_active"] and o["target_median"] > float(holder["value"]) + 1:
        answer += (f" {holder['player_name']} is still playing, so the target is his projected "
                   f"final total, about {fmt(o['target_median'])}.")
    elif o["holder_active"]:
        answer += f" {holder['player_name']} is still playing, so the target may still rise."
    if o["median_year"] and o["p_pass"] >= 0.01:
        answer += f" When he does get there, it's typically around {o['median_year']:.0f}."
    if o["comp_examples"]:
        answer += (f" Closest comparable starts: {', '.join(o['comp_examples'][:4])}"
                   f" ({o['comps']} careers in all).")
    answer += f" Older careers are adjusted to how many {words} there are in today's game."
    table = pd.DataFrame([
        {"measure": "now", stat: round(o["total"])},
        {"measure": "projected final (median)", stat: round(o["final_median"])},
        {"measure": "projected final (90th pct)", stat: round(o["final_p90"])},
        {"measure": "target", stat: round(o["target_median"])},
    ])
    return {"answer": answer, "table": table,
            "data": {"method": _odds_method(o, p, name, words, holder, fmt),
                     "chance": p, "p_pass": o["p_pass"], "p_smooth": o["p_smooth"],
                     "comparables": o["comp_examples"]}}


def _one_in(p):
    return f"1 in {1 / p:,.0f}" if p > 0 else "none"


def _era_step(words, holder, fmt, adjusted):
    text = (f"Each player-season is multiplied by today's league rate of {words} (per team per game, "
            f"last 3 full seasons) divided by that season's rate, capped between 0.5x and 2x. A season "
            f"from a low-{words} era counts for more; one from a high era counts for less.")
    if adjusted:
        text += (f" {holder['player_name']}'s {fmt(holder['value'])} is worth about {adjusted:,} "
                 f"in today's terms.")
    return {"title": "Put every career in today's terms", "text": text}


def _horizon_method(r, stat, words, holder, fmt, now):
    """The model's steps with this question's own numbers, for the 'How we got this' panel."""
    m = r["method"]
    target = r["target_median"]
    top = ", ".join(f"{t['name']} {t['adjusted']:,}" for t in m["top_finished"])
    ratio = target / m["tail_floor"]
    if r["tail"] == "power":
        shape = (f"Above {m['tail_floor']:,} (the top {m['tail_k']}), the count of careers falls off "
                 f"like a power law: each doubling of the total leaves about {2 ** -m['alpha']:.0%} as "
                 f"many careers (exponent {m['alpha']}).")
        scale = (f"{fmt(target)} is {ratio:.2f}x that floor, so the share drops by "
                 f"{ratio:.2f}^{m['alpha']} = {ratio ** m['alpha']:,.0f}x.")
    else:
        shape = (f"Above {m['tail_floor']:,} (the top {m['tail_k']}), the count of careers falls off "
                 f"exponentially: every {m['beta']:,} more {words} leaves about 37% as many careers.")
        scale = (f"{fmt(target)} is {target - m['tail_floor']:,.0f} above that floor, so the share "
                 f"drops by {math.exp((target - m['tail_floor']) / m['beta']):,.0f}x.")
    steps = [
        _era_step(words, holder, fmt, m["holder_adjusted"]),
        {"title": "Measure how rare huge careers are",
         "text": (f"The base is {m['finished']:,} finished careers: players who debuted from "
                  f"{m['debut_from']} to {m['debut_to']}, so every one is over. The biggest, in today's "
                  f"terms: {top}. {shape} The model fits both a power-law curve and an exponential "
                  f"one, then keeps whichever better reproduces the ranks of those top careers.")},
        {"title": "Odds for one new player",
         "text": (f"{m['tail_k']} of {m['finished']:,} careers ({m['tail_k'] / m['finished']:.2%}) "
                  f"passed {m['tail_floor']:,}. {scale} One rookie's chance of a career past "
                  f"{fmt(target)}: {_one_in(m['p_one'])}.")},
        {"title": "Odds for a whole rookie class",
         "text": (f"About {m['per_year']:.0f} players debut each year (average of the last 10). "
                  f"{m['per_year']:.0f} x {_one_in(m['p_one'])} = {r['lambda']:.3f} record-level careers "
                  f"per class, or one every {r['classes_per_career']:.0f} classes."
                  if r["lambda"] > 0 else "No class is expected to produce one.")},
        {"title": "Players already in the league",
         "text": (f"{r['contenders']} active player{'s' if r['contenders'] != 1 else ''} already "
                  f"{'have' if r['contenders'] != 1 else 'has'} at least a quarter of the target. Each "
                  f"is projected {m['sims']:,} times by borrowing the rest of a career from one of the "
                  f"{m['neighbors']} finished careers most like his at the same season: closest total "
                  f"so far, output over the last two seasons (counted double), and age."
                  + (f" The record holder is active, so his own projected finish, about {fmt(target)}, "
                     f"is the target." if r["holder_active"] else ""))},
        {"title": f"Simulate {m['sims']:,} futures, {m['years']} years each",
         "text": ("In each future, every year's class gets a random number of record-level careers "
                  f"(Poisson, averaging {r['lambda']:.3f}). Each one follows the season-by-season shape "
                  f"of one of the {m['elite_shapes']} biggest finished careers, so it passes the mark "
                  "late, the way real record careers do. Active players' projections race them. The "
                  "first year anyone passes the mark is recorded.")},
        {"title": "Read off the answer",
         "text": ((f"Half the futures see the record broken by {now + r['median_years']:.0f} "
                   f"({r['median_years']:.0f} years), which is the headline year. "
                   if not math.isinf(r["median_years"]) else
                   "Fewer than half the futures see the record broken within 100 years. ")
                  + f"The chances by 2035, 2040 and 2050 are the share of futures broken by then.")},
        {"title": "What it assumes",
         "text": (f"The league keeps producing {words} at today's rate, careers keep the same spread "
                  f"as those since {m['debut_from']}, and about {m['per_year']:.0f} players keep "
                  "debuting each year. A rule change or a shift in style would move the answer.")},
    ]
    return steps


def _odds_method(o, p, name, words, holder, fmt):
    comps = "; ".join(f"{c['name']} ({c['then']:,} then, finished {c['final']:,}, scaled to "
                      f"{c['scaled_final']:,})" for c in o["comp_detail"][:4])
    return [
        _era_step(words, holder, fmt, None),
        {"title": "Find careers that started like his",
         "text": (f"Out of {o['finished']:,} finished careers, the model takes the {o['neighbors']} "
                  f"most like {name}'s after {o['seasons']} season{'s' if o['seasons'] != 1 else ''}: "
                  f"closest total so far, output over the last two seasons (counted double), and age. "
                  f"Closest four: {comps}."
                  + (f" Across all {len(o['comp_detail'])}, scaled finishes run from "
                     f"{min(c['scaled_final'] for c in o['comp_detail']):,} to "
                     f"{max(c['scaled_final'] for c in o['comp_detail']):,}; the more distant matches "
                     f"mostly finished lower." if o["comp_detail"] else ""))},
        {"title": "Borrow the rest of their careers",
         "text": (f"Each comparable's remaining seasons are scaled by how far ahead or behind {name} "
                  f"is, then added to his real total. Drawing {o['sims']:,} of them gives a spread of "
                  f"finishes: median {fmt(o['final_median'])}, 90th percentile {fmt(o['final_p90'])}.")},
        {"title": "Count the finishes that pass the record",
         "text": ((f"{o['p_pass']:.1%} of the {o['sims']:,} projected careers pass "
                   f"{fmt(o['target_median'])}." if o["p_pass"] > 0 else
                   f"None of the {o['sims']:,} projected careers pass {fmt(o['target_median'])}.")
                  + ("" if o["p_pass"] >= 0.01 else
                     f" Only {o['neighbors']} real careers can be drawn, and none may come close, so the "
                     f"model also fits a smooth (lognormal) curve to the projected finishes and reads the "
                     f"chance from its tail: {_one_in(o['p_smooth'])}. The answer uses the larger of "
                     f"the two."))},
        {"title": "What it assumes",
         "text": (f"{name} ages and holds up like the players most similar to him so far. Injuries, a "
                  "role change or an unusually long career are what would beat these odds.")},
    ]


def _record_horizon(stat, words, board, fmt):
    """When will anyone break the record: a simulation of future careers
    (engine/record_horizon.py), not a projection of today's challengers."""
    from engine import record_horizon as RH
    holder = board.iloc[0]
    totals, seasons, births = _career_inputs()
    try:
        r = RH.horizon(totals, seasons, stat, float(holder["value"]),
                       holder_id=int(holder["player_id"]),
                       births=births)
    except ValueError as e:
        raise QueryError(f"Not enough career data loaded: {e}.")
    now = int(CURRENT_SEASON[:4])
    record = f"{holder['player_name']}'s {fmt(holder['value'])} {words}"
    med, lo, hi = r["median_years"], r["p10_years"], r["p90_years"]
    hi_text = "never within a century" if math.isinf(hi) else f"{hi:.0f} years"
    if math.isinf(med):
        answer = (f"Probably not this century: in most simulated futures nobody passes {record} "
                  "within 100 years.")
    else:
        answer = (f"Around {now + med:.0f}: the median is {med:.0f} years from now "
                  f"(80% range: {lo:.0f} years to {hi_text}) until someone passes {record}.")
    if not math.isinf(r["classes_per_career"]):
        answer += (f" In today's terms, a career that big comes from about one in "
                   f"{r['classes_per_career']:.0f} rookie classes")
        answer += (f", and takes about {r['career_seasons']:.0f} seasons to get there."
                   if r["career_seasons"] else ".")
    answer += (f" Chance it's broken by 2035: {r['p_by'][2035]:.0%}; by 2040: {r['p_by'][2040]:.0%};"
               f" by 2050: {r['p_by'][2050]:.0%}.")
    actives = {k: v for k, v in r["sources"].items() if k != "a player not in the league yet"}
    if actives:
        top = max(actives, key=actives.get)
        share = sum(actives.values())
        answer += (f" Someone already in the league gets there first in {share:.0%} of futures"
                   f" (most often {top}, {actives[top]:.0%}).")
    else:
        answer += " Nobody now in the league gets there in the simulations; it falls to a future player."
    if r["holder_active"] and r["target_median"] > float(holder["value"]) + 1:
        answer += (f" {holder['player_name']} is still adding to it; the target is his projected "
                   f"final total, about {fmt(r['target_median'])}.")
    elif r["holder_active"]:
        answer += (f" {holder['player_name']} is still adding to it, so the real target will end up "
                   f"higher than today's mark.")
    answer += (f" Older careers are adjusted to how many {words} there are in today's game, assumed to hold"
               + ("; three-point rates are still rising, so treat this one loosely." if stat == "fg3m" else "."))
    table = pd.DataFrame([{"by": str(y), "chance": v} for y, v in r["p_by"].items()]
                         + ([{"by": "never (100 yrs)", "chance": r["p_never"]}] if r["p_never"] else []))
    chart = {"type": "horizon", "record": record, "now": now,
             "curve": [c for c in r["curve"] if c["year"] <= now + 80],
             "median_year": None if math.isinf(med) else now + med}
    return {"answer": answer, "table": table,
            "data": {"chart": chart, "method": _horizon_method(r, stat, words, holder, fmt, now),
                     "median_years": med, "p_by": r["p_by"],
                     "sources": r["sources"], "tail": r["tail"]}}


def rebounding(params):
    """Why 20-rebound games faded: available rebounds, minutes, share while on
    the floor, height (engine/rebounding.py)."""
    from engine import careers
    from engine import history as H
    from engine import rebounding as RB
    with _connect() as conn:
        totals = careers.load(conn)
        _, league = H.load(conn)
        try:
            sizes = pd.read_sql("SELECT * FROM player_size", conn)
        except pd.errors.DatabaseError:
            sizes = pd.DataFrame()
    if totals.empty or league.empty or sizes.empty:
        raise QueryError("This needs season totals, heights and league history. Run: "
                         "venv/bin/python seed.py --history and venv/bin/python seed.py --careers")
    df = RB.seasons_table(totals, league, sizes)
    a, b, eff = RB.breakdown(df)
    then, now = RB.THEN, f"the last {RB.RECENT} seasons"
    pct = lambda v: f"{'+' if v > 0 else '−'}{abs(v):.0%}"
    causes = sorted([("fewer rebounds to grab", eff["available"]),
                     ("fewer minutes", eff["top_mpg"])], key=lambda c: c[1])
    answer = (f"Mostly {causes[0][0]} and {causes[1][0]}, not smaller players. "
              f"The league's top {RB.TOP_N} rebounders averaged {a['top_rpg']:.1f} a game in the "
              f"{then} and {b['top_rpg']:.1f} over {now}. "
              f"Rebounds available per game fell from {a['available']:.0f} to {b['available']:.0f} "
              f"because fewer shots miss: {a['misses']:.0f} misses a game then, {b['misses']:.0f} now "
              f"(teams took more shots then and made {a['fg_pct']:.0%} of them, vs {b['fg_pct']:.0%} now). "
              f"That alone is {pct(eff['available'])}. "
              f"Their minutes fell from {a['top_mpg']:.0f} to {b['top_mpg']:.0f}, {pct(eff['top_mpg'])}. "
              f"Pulling the other way, they grab more of the rebounds while on the floor: "
              f"{a['share_on_floor']:.1%} of the game's rebounds then, {b['share_on_floor']:.1%} now "
              f"({pct(eff['share_on_floor'])}). "
              f"Size isn't it: they average {RB.height_text(b['height_top'])} now vs "
              f"{RB.height_text(a['height_top'])} then. Teammates do collect more of the team's "
              f"rebounds (the top rebounder takes {b['team_share']:.0%} of his team's, down from "
              f"{a['team_share']:.0%}), but that's the minutes: per minute he takes more.")
    a2, _, eff2 = RB.breakdown(df, "2000s")
    answer += (f" Since the 2000s the top rebounders' average has moved from {a2['top_rpg']:.1f} to "
               f"{b['top_rpg']:.1f}: minutes kept falling ({pct(eff2['top_mpg'])}), while more "
               f"available rebounds ({pct(eff2['available'])}) and a bigger share on the floor "
               f"({pct(eff2['share_on_floor'])}) made up for it.")
    with _connect() as conn:
        p36 = RB.per36_by_decade(conn, current=CURRENT_SEASON)
    p36_text, _ = RB.per36_summary(p36)
    if p36_text:
        answer += " " + p36_text
    keep = df[df["season"] >= "1955-56"]
    def series(col, scale=1.0, digits=1):
        return [{"season": r["season"], "value": round(float(r[col]) * scale, digits)}
                for _, r in keep.iterrows() if pd.notna(r[col])]
    groups = [
        {"label": "Top-10 rebounders, per game", "then": round(a["top_rpg"], 1), "now": round(b["top_rpg"], 1),
         "unit": "", "points": series("top_rpg")},
        {"label": "Rebounds available per game", "then": round(a["available"]), "now": round(b["available"]),
         "unit": "", "points": series("available", digits=0)},
        {"label": "Their minutes per game", "then": round(a["top_mpg"]), "now": round(b["top_mpg"]),
         "unit": "min", "points": series("top_mpg")},
        {"label": "Share grabbed while on the floor", "then": round(a["share_on_floor"] * 100, 1),
         "now": round(b["share_on_floor"] * 100, 1), "unit": "%", "points": series("share_on_floor", 100)},
        {"label": "Share of his team's rebounds", "then": round(a["team_share"] * 100), "now": round(b["team_share"] * 100),
         "unit": "%", "points": series("team_share", 100, 0)},
        {"label": "Their height (inches)", "then": round(a["height_top"], 1), "now": round(b["height_top"], 1),
         "unit": "in", "points": series("height_top")},
    ]
    chart = {"type": "trends", "then_label": then, "now_label": f"last {RB.RECENT}", "groups": groups}
    table = pd.DataFrame([{"factor": g["label"], "then": g["then"], "now": g["now"]} for g in groups])
    if len(p36):
        table = pd.concat([table, pd.DataFrame([
            {"factor": f"20-rebound games per 1,000 team games ({RB.THEN} → 2020s)",
             "then": round(float(p36.iloc[0]["raw_rate"]), 1), "now": round(float(p36.iloc[-1]["raw_rate"]), 1)},
            {"factor": f"20-per-36 games ({RB.P36_MIN}+ min) per 1,000 team games",
             "then": round(float(p36.iloc[0]["per36_rate"]), 1), "now": round(float(p36.iloc[-1]["per36_rate"]), 1)}])],
            ignore_index=True)
    return {"answer": answer, "table": table, "data": {"chart": chart, "effects": eff}}


def projection(params):
    """Long-run projections: 82-0, beating 73-9, 0-82, a 100-point game, a
    50-point average (engine/projections.py; cached for the day)."""
    from engine import projections as P
    key = params.get("key")
    if key not in P.KEYS:
        raise QueryError("Unknown projection.")
    with _connect() as conn:
        try:
            it = P.item(conn, key)
        except ValueError as e:
            raise QueryError(f"Not enough data loaded for that projection: {e}.")
    if not it:
        raise QueryError("This needs every team's game results. Run: venv/bin/python seed.py --teams")
    years = it.get("years")
    soon = years is not None and math.isfinite(years) and years < 100
    answer = (f"{it['when']}, about {years:.0f} years from now. " if soon else f"{it['when']}. ") + it["summary"]
    table = pd.DataFrame([{"by": y, "chance": c} for y, c in it["chances"].items()])
    return {"answer": answer, "table": table, "data": {"method": it["method"], "projection": it}}


# ---------------------------------------------------------------- coaches

_COACH_CACHE = {}


def _coach_frames():
    """coach_games and coach_stints (engine/coaches.py), loaded once per day."""
    from engine import coaches as C
    day = datetime.date.today().isoformat()
    if _COACH_CACHE.get("day") != day:
        with _connect() as conn:
            cg, st = C.load(conn)
        _COACH_CACHE.update(day=day, cg=cg, st=st)
    return _COACH_CACHE["cg"], _COACH_CACHE["st"]


def _ordinal(n):
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _span(first, last):
    """'1996-97 to 2025-26', or one season when they match."""
    return first if first == last else f"{first} to {last}"


def _wl(w, l):
    return f"{int(w):,}-{int(l):,} ({w / (w + l):.3f})".replace("(0.", "(.")


def _coach_method(cg, st, extra=()):
    confirmed = cg["confirmed"].mean() if len(cg) else 0
    matched = st["matched"].mean() if len(st) else 0
    return [
        {"title": "Who coached each team, and when",
         "text": (f"Each franchise's head-coach list on Wikipedia (the 'List of … head coaches' pages, "
                  f"CC BY-SA 4.0) gives every coach's term and regular-season record: {len(st):,} stints "
                  f"in all.")},
        {"title": "Line the stints up with the games",
         "text": (f"Each team's {cg['season'].nunique()} seasons of game results are walked in date order, "
                  f"and each coach is given the run of games whose wins and losses match his listed record, "
                  f"inside his listed years. {matched:.0%} of stints match exactly; the rest fill the gaps "
                  f"between matched coaches. {confirmed:.0%} of the {len(cg):,} coach-games come from an "
                  f"exact match.")},
        *extra,
    ]


def coach(params):
    """Head-coach questions: one coach's record, career leaders, longest tenures,
    head to head, mid-season firings, and how much new coaches change a team."""
    from engine import coach_stats as S
    cg, st = _coach_frames()
    if cg.empty:
        raise QueryError("This needs the head-coach tables. Run: venv/bin/python seed.py --coaches")
    kind = params.get("kind", "leaders")
    team_id = None
    if params.get("team"):
        from nba_api.stats.static import teams as T
        t = T.find_team_by_abbreviation(params["team"])
        team_id = t["id"] if t else None
    scoped = cg[cg["team_id"] == team_id] if team_id else cg
    team_name = f"the {t['nickname']}" if team_id else None
    method = _coach_method(cg, st)

    if kind == "record":
        name = params["coach"]
        c = scoped[scoped["coach"] == name]
        if c.empty:
            raise QueryError(f"No games found for {name}" + (f" with {team_name}." if team_name else "."))
        w, n = int(c["win"].sum()), len(c)
        car = S.careers(cg)
        rank = int(car.index[car["coach"] == name][0]) + 1
        teams = S.by_team(cg, name)
        where = (f"with {team_name}" if team_name else
                 f"all with {teams['team'].iloc[0]}" if len(teams) == 1 else
                 f"with {len(teams)} teams")
        answer = (f"{name} went {_wl(w, n - w)} in {n:,} regular-season games, "
                  f"{_span(c['season'].min(), c['season'].max())}, {where}. ")
        if not team_name:
            answer += f"That ranks {_ordinal(rank)} all-time in wins."
        table = teams[["team", "first", "last", "games", "wins", "losses", "pct"]].rename(
            columns={"first": "from", "last": "to"})
        return {"answer": answer.strip(), "table": table, "data": {"method": method}}

    if kind == "head_to_head":
        a, b = params["coaches"]
        h = S.head_to_head(cg, a, b)
        if not h["games"]:
            raise QueryError(f"{a} and {b} never coached against each other in the regular season.")
        lead = (f"{a} leads {b} {h['a_wins']}-{h['b_wins']}" if h["a_wins"] > h["b_wins"] else
                f"{b} leads {a} {h['b_wins']}-{h['a_wins']}" if h["b_wins"] > h["a_wins"] else
                f"{a} and {b} are even at {h['a_wins']}-{h['b_wins']}")
        answer = (f"{lead} in {h['games']} regular-season meetings, {_span(h['first'], h['last'])}.")
        table = pd.DataFrame([{"coach": a, "wins": h["a_wins"]}, {"coach": b, "wins": h["b_wins"]}])
        return {"answer": answer, "table": table, "data": {"method": method}}

    if kind == "tenure":
        g = scoped.groupby(["coach", "team_id"]).agg(team=("team", "last"), games=("win", "size"),
                                                    wins=("win", "sum"), first=("season", "min"),
                                                    last=("season", "max")).reset_index()
        g["seasons"] = g.apply(lambda r: int(r["last"][:4]) - int(r["first"][:4]) + 1, axis=1)
        g = g.sort_values("games", ascending=False).head(10)
        top = g.iloc[0]
        answer = (f"{top['coach']} coached {team_name or top['team']} for {top['games']:,} regular-season games over "
                  f"{top['seasons']} seasons ({_span(top['first'], top['last'])}), the longest "
                  + (f"run in {team_name[4:]} history." if team_name else "run with one team."))
        table = g[["coach", "team", "first", "last", "seasons", "games", "wins"]].rename(
            columns={"first": "from", "last": "to"})
        return {"answer": answer, "table": table, "data": {"method": method}}

    if kind == "firing":
        ch, sm = S.firings(cg)
        if not sm:
            raise QueryError("Not enough mid-season changes to compare.")
        steps = [{"title": "Find the mid-season changes",
                  "text": (f"A change is a team-season where the coach of record switches with at least 10 "
                           f"games on each side: {sm['changes']} since {sm['first']}.")},
                 {"title": "Compare with teams that kept their coach",
                  "text": ("Bad teams tend to play better later anyway, so each change is compared with "
                           "teams that kept their coach and had a similar win% (within 6 points) at the same "
                           f"point in the season. {sm['compared']} changes had at least 20 such teams.")}]
        answer = (f"Teams that changed coaches mid-season won {sm['before']:.1%} of games before and "
                  f"{sm['after']:.1%} after, a gain of {sm['change'] * 100:.1f} points. But similar teams that "
                  f"kept their coach gained {sm['expected'] * 100:.1f} points over the same stretch, so the "
                  + (f"change itself made no real difference ({sm['beyond'] * 100:+.1f} points). "
                     if abs(sm["beyond"]) < 0.015 else
                     f"change itself added {sm['beyond'] * 100:+.1f} points. ")
                  + f"{sm['improved']:.0%} of fired-coach teams improved; {sm['beat_expected']:.0%} beat the "
                  f"comparison.")
        if team_id:
            ids = cg.drop_duplicates(["season", "team"]).set_index(["season", "team"])["team_id"]
            ch = ch[[ids.get((a, b)) == team_id for a, b in zip(ch["season"], ch["team"])]]
        rows = ch
        rows = rows.tail(10).iloc[::-1]
        if team_name and rows.empty:
            answer += f" {team_name.capitalize()[:4]}{team_name[4:]} have had no mid-season change in this data."
        table = pd.DataFrame({"season": rows["season"], "team": rows["team"], "out": rows["out"],
                              "in": rows["in"], "won before": rows["before"].map("{:.0%}".format),
                              "won after": rows["after"].map("{:.0%}".format)})
        return {"answer": answer, "table": table,
                "data": {"method": _coach_method(cg, st, steps), "summary": sm}}

    if kind == "effect":
        eff, new, fit = S.coach_effects(cg)
        steps = [{"title": "Measure the usual year-to-year drift",
                  "text": (f"Across every team-season, next year's average margin is about "
                           f"{fit['slope']:.2f} times this year's: good teams slip and bad teams recover "
                           f"without any coaching change.")},
                 {"title": "Score each new coach against it",
                  "text": (f"For each of {fit['n']} coaches' first full seasons with a new team, the effect is "
                           f"the team's margin minus what that drift predicted. A coach's number averages his "
                           f"arrivals (at least 2 for the leaderboard).")}]
        method = _coach_method(cg, st, steps)
        if params.get("coach"):
            name = params["coach"]
            mine = new[new["coach"] == name]
            if mine.empty:
                raise QueryError(f"{name} has no full first season with a new team in this data.")
            avg = mine["beyond"].mean()
            answer = (f"In {len(mine)} first season{'s' if len(mine) > 1 else ''} with a new team, {name}'s "
                      f"teams finished {avg:+.1f} points per game better than their previous margin "
                      f"predicted.")
            table = pd.DataFrame({"season": mine["season"], "team": mine["team"],
                                  "before": mine["prev_margin"].round(1), "after": mine["margin"].round(1),
                                  "beyond expected": mine["beyond"].round(1)})
            return {"answer": answer, "table": table, "data": {"method": method}}
        top, bottom = eff.head(5), eff.tail(3)
        answer = (f"{top.iloc[0]['coach']} did the most for new teams: {top.iloc[0]['beyond']:+.1f} points per "
                  f"game beyond expectation across {top.iloc[0]['arrivals']} arrivals. "
                  f"{bottom.iloc[-1]['coach']} did the least ({bottom.iloc[-1]['beyond']:+.1f}).")
        rows = pd.concat([top, bottom])
        table = pd.DataFrame({"coach": rows["coach"], "arrivals": rows["arrivals"],
                              "beyond expected": rows["beyond"].round(1),
                              "teams": rows["teams"].map(lambda t: ", ".join(dict.fromkeys(t)))})
        return {"answer": answer, "table": table, "data": {"method": method}}

    # leaders
    car = S.careers(scoped)
    if params.get("active"):
        car = car[car["active"]]
    sort = params.get("sort", "wins")
    if sort == "pct":
        car = car[car["games"] >= 400].sort_values("pct", ascending=False)
    elif sort == "games":
        car = car.sort_values("games", ascending=False)
    car = car.head(10)
    if car.empty:
        raise QueryError("No coaches match that.")
    top = car.iloc[0]
    who = ("active coach" if params.get("active") else "coach") + (f" in {team_name[4:]} history" if team_name else "")
    if sort == "pct":
        answer = (f"{top['coach']} has the best winning percentage of any {who} with 400+ games: "
                  f"{_wl(top['wins'], top['losses'])}.")
    elif sort == "games":
        answer = f"{top['coach']} has coached the most games of any {who}: {top['games']:,}."
    else:
        answer = (f"{top['coach']} has the most regular-season wins of any {who}: {top['wins']:,}, "
                  f"against {top['losses']:,} losses ({top['pct']:.3f}).".replace("(0.", "(."))
    table = pd.DataFrame({"coach": car["coach"], "wins": car["wins"], "losses": car["losses"],
                          "pct": car["pct"].round(3), "from": car["first"], "to": car["last"],
                          "teams": car["teams"].map(", ".join)})
    return {"answer": answer, "table": table, "data": {"method": method}}


def discipline(params):
    """Technical fouls, flagrant fouls or ejections this season (engine/discipline.py).

    params: stat ("tech" default, "flagrant", "ejections"), player (optional),
    team (abbreviation, optional), limit (default 10).
    """
    from engine import discipline as D
    stat = params.get("stat", "tech")
    if stat not in D.LABELS:
        raise QueryError("stat should be tech, flagrant or ejections.")
    label = D.LABELS[stat]
    with _connect() as conn:
        df = D.load(conn)
    if df.empty:
        raise QueryError(f"{label.capitalize()} aren't loaded, and ESPN couldn't be reached.")
    season = df["season"].iloc[0]

    def count(n, word=stat):
        return f"{n} {D.SINGULAR[word] if n == 1 else D.LABELS[word]}"

    if params.get("player"):
        player = _resolve_player(params["player"])
        hit = df[df["player_name"].map(D._key) == D._key(player["full_name"])]
        if hit.empty:
            raise QueryError(f"{player['full_name']} hasn't played in {season}.")
        row = hit.iloc[0]
        rank = int((df[stat] > row[stat]).sum()) + 1
        answer = f"{player['full_name']} has {count(int(row[stat]))} in {season}"
        if row[stat] > 0:
            ties = int((df[stat] == row[stat]).sum())
            answer += (", the most in the league" if rank == 1 and ties == 1 else
                       f", {'tied for ' if ties > 1 else ''}{_ordinal(rank)} in the league")
        others = [count(int(row[c]), c) for c in D.LABELS if c != stat]
        answer += f" ({', '.join(others)}, {int(row['gp'])} games)."
        table = hit[["player_name", "team", "gp", "tech", "flagrant", "ejections"]].reset_index(drop=True)
        return {"answer": answer, "table": table,
                "data": {"value": int(row[stat]), "rank": rank, "source": "ESPN"}}

    if params.get("team"):
        df = df[df["team"] == params["team"].upper()]
        if df.empty:
            raise QueryError("No players found for that team.")
    df = df.sort_values([stat, "gp"], ascending=[False, True])
    table = df.head(int(params.get("limit", 10)))[
        ["player_name", "team", "gp", "tech", "flagrant", "ejections"]].reset_index(drop=True)
    table.insert(0, "rank", df[stat].rank(method="min", ascending=False).head(len(table)).astype(int).values)
    top = table.iloc[0]
    if top[stat] == 0:
        return {"answer": f"No one has any {label} in {season} yet.", "table": table, "data": {}}
    leaders = table[table[stat] == top[stat]]
    names = " and ".join(f"{r.player_name} ({r.team})" for r in leaders.itertuples())
    verb = "lead" if len(leaders) > 1 else "leads"
    from engine.vocab import TEAMS
    team = params.get("team", "").upper()
    scope = f"the {TEAMS[team][0].capitalize()}" if team in TEAMS else "the league"
    with_one = int((df[stat] > 0).sum())
    answer = (f"{names} {verb} {scope} with {count(int(top[stat]))} in {season}. "
              f"{with_one} {'player has' if with_one == 1 else 'players have'} at least one.")
    if stat == "tech":
        answer += " A player is suspended one game at 16 technicals, and again every two after."
    return {"answer": answer, "table": table,
            "data": {"leader": top["player_name"], "value": int(top[stat]), "source": "ESPN"}}


def _team_playoffs(team, season):
    """{w, l, last_opp} for a team's playoff run that season, from its
    players' playoff games; None if it didn't make it (or it isn't stored)."""
    sid = "4" + season[:4]
    with _connect() as conn:
        try:
            g = pd.read_sql("SELECT DISTINCT game_id, game_date, matchup, wl FROM playoff_games "
                            "WHERE season_id = ? AND substr(matchup, 1, 3) = ?", conn, params=[sid, team])
        except pd.errors.DatabaseError:
            return None
    g = g.drop_duplicates("game_id")
    if g.empty:
        return None
    g["date"] = pd.to_datetime(g["game_date"], format="mixed")
    g = g.sort_values("date")
    return {"w": int((g["wl"] == "W").sum()), "l": int((g["wl"] == "L").sum()), "last_opp": g["matchup"].iloc[-1][-3:]}


def _team_leaders(team, season, n=3):
    """[(name, points a game)] for a team's top scorers that season (half its
    games or more), from season totals."""
    with _connect() as conn:
        try:
            t = pd.read_sql("SELECT player_name, gp, pts FROM season_totals_all WHERE team = ? AND season = ?",
                            conn, params=[team, season])
        except pd.errors.DatabaseError:
            return []
    t = t[t["gp"] > 0]
    if t.empty:
        return []
    t = t[t["gp"] >= 0.5 * t["gp"].max()].assign(ppg=lambda d: d["pts"] / d["gp"]).sort_values("ppg", ascending=False)
    return [(r.player_name, float(r.ppg)) for r in t.head(n).itertuples()]


def team_record(params):
    """Best (or worst) regular-season records by win percentage (team_games).

    params: kind ("best" default, or "worst"), season (only that season: the
    standings, unfinished for the current one), team (that franchise's seasons,
    under every name it played), limit (default 10). All-time lists use
    finished seasons only, so a hot start doesn't top them.
    """
    from engine import team_seasons as T
    from engine.vocab import TEAMS
    kind = params.get("kind", "best")
    if kind not in ("best", "worst", "season"):
        raise QueryError("kind should be 'best', 'worst' or 'season'.")
    with _connect() as conn:
        try:
            table = T.seasons(conn)
        except Exception:
            raise QueryError("Team results aren't loaded (run seed.py --teams).")
    if table.empty:
        raise QueryError("Team results aren't loaded (run seed.py --teams).")

    from engine import champions
    with _connect() as conn:
        names = champions.team_names(conn)

    def name(row):
        """'Charlotte Bobcats' for CHA in 2011-12: the name that season."""
        full = champions.team_name(names, row["team"], row["season"])
        if full == row["team"] and row["team"] in TEAMS:
            full = TEAMS[row["team"]][0].title()
        return full

    season = params.get("season")
    scope = "ever"
    if season:
        table = table[table["season"] == season]
        scope = f"in {season}" + (" so far" if season == CURRENT_SEASON else "")
    else:
        table = table[table["season"] != CURRENT_SEASON]
    if params.get("team"):
        abbr = params["team"].upper()
        ids = table.loc[table["team"] == abbr, "team_id"].unique()
        if not len(ids):
            ids = T.seasons(_connect()).query("team == @abbr")["team_id"].unique()
        table = table[table["team_id"].isin(ids)]
        if table.empty:
            raise QueryError("No seasons found for that team.")
    if table.empty:
        raise QueryError("No team seasons match that.")
    if kind == "season":
        # one team, one season: "bulls 1996 record"
        if not (season and params.get("team")):
            raise QueryError("Name a team and a season.")
        row = table.iloc[0]
        everyone = T.seasons(_connect())
        league = everyone[everyone["season"] == season].sort_values("pct", ascending=False)
        rank = int((league["pct"] > row["pct"]).sum()) + 1
        so_far = season == CURRENT_SEASON
        answer = (f"The {season} {name(row)} {'are' if so_far else 'went'} "
                  f"{int(row['wins'])}-{int(row['losses'])} ({f'{row.pct:.3f}'.lstrip('0')})"
                  f"{' so far' if so_far else ''}, "
                  + ("the best record in the league" if rank == 1 else
                     f"{_ordinal(rank)} of {len(league)} teams")
                  + (f", outscoring opponents by {row['net']:.1f} a game." if row["net"] >= 0 else
                     f", outscored by {-row['net']:.1f} a game."))
        if not so_far:
            all_time = everyone[everyone["season"] != CURRENT_SEASON]
            ever = int((all_time["pct"] > row["pct"]).sum()) + 1
            tied = int((all_time["pct"] == row["pct"]).sum()) > 1
            if ever == 1 and not tied:
                answer += " That's the best record ever."
            elif ever <= 25:
                answer += (f" That's {'tied for ' if tied else ''}the {_ordinal(ever)}-best record "
                           "ever by winning percentage.")
            with _connect() as conn:
                champ = conn.execute("SELECT team FROM champions WHERE season = ?",
                                     (season,)).fetchone() if conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE name = 'champions'").fetchone() else None
            # the playoffs, from the players' playoff games
            po = _team_playoffs(row["team"], season)
            if champ and champ[0] == row["team"]:
                answer += " They won the championship" + (f" ({po['w']}-{po['l']} in the playoffs)." if po else ".")
            else:
                champ_name = name({"team": champ[0], "season": season}) if champ else None
                if po and champ and po["last_opp"] == champ[0]:
                    answer += f" They went {po['w']}-{po['l']} in the playoffs and lost the Finals to the {champ_name}."
                else:
                    if po:
                        answer += (f" In the playoffs they went {po['w']}-{po['l']}, out against the "
                                   f"{name({'team': po['last_opp'], 'season': season})}.")
                    elif rank and not so_far:
                        answer += " They missed the playoffs."
                    if champ:
                        answer += f" The {champ_name} won the title."
        leaders = _team_leaders(row["team"], season)
        if leaders:
            answer += " Leading scorers: " + ", ".join(f"{n} {v:.1f}" for n, v in leaders) + " points a game."
        out = pd.DataFrame([{"season": season, "team": row["team"], "team_name": name(row),
                             "wins": int(row["wins"]), "losses": int(row["losses"]),
                             "pct": round(float(row["pct"]), 3), "net": round(float(row["net"]), 1),
                             "league_rank": rank}])
        return {"answer": answer, "table": out,
                "data": {"wins": int(row["wins"]), "losses": int(row["losses"])}}
    table = table.sort_values(["pct", "wins"], ascending=kind == "worst")
    top = table.head(int(params.get("limit", 10))).reset_index(drop=True)
    out = top[["season", "team", "wins", "losses", "pct", "net"]].copy()
    out.insert(0, "rank", range(1, len(out) + 1))
    out["pct"] = out["pct"].round(3)
    out["net"] = out["net"].round(1)

    lead = top.iloc[0]
    poss = lambda n: n + ("'" if n.endswith("s") else "'s")
    rec = lambda r: f"{int(r['wins'])}-{int(r['losses'])}"
    pct = lambda r: f"{r['pct']:.3f}".lstrip("0")
    adjective = "best" if kind == "best" else "worst"
    if params.get("team"):
        abbr = params["team"].upper()
        franchise = champions.team_name(names, abbr, CURRENT_SEASON)
        if franchise == abbr and abbr in TEAMS:
            franchise = TEAMS[abbr][0].title()
        answer = (f"The {poss(franchise)} {adjective} regular season {scope if season else 'ever'} "
                  f"is {rec(lead)} ({pct(lead)}) in {lead['season']}")
        if name(lead) != franchise:
            answer += f", as the {name(lead)}"
        answer += "."
    elif season:
        answer = (f"The {adjective} record {scope} is the {poss(name(lead))} {rec(lead)} "
                  f"({pct(lead)}).")
    else:
        answer = (f"The {adjective} regular-season record ever is {rec(lead)} ({pct(lead)}), "
                  f"the {lead['season']} {name(lead)}.")
    rest = top.iloc[1:4]
    if len(rest) and not params.get("team"):
        answer += " Next: " + "; ".join(
            f"{rec(r)}, {'' if season else r['season'] + ' '}{name(r)}" for _, r in rest.iterrows()) + "."
    elif len(rest):
        answer += " Next: " + "; ".join(
            f"{rec(r)} in {r['season']}" + (f" (as the {name(r)})" if name(r) != franchise else "")
            for _, r in rest.iterrows()) + "."
    out.insert(3, "team_name", [name(r) for _, r in top.iterrows()])
    if not season and not params.get("team"):
        answer += (" Ranked by winning percentage, since early seasons were shorter than 82 games;"
                   " this season isn't counted until it ends.")
    return {"answer": answer, "table": out,
            "data": {"leader": f"{lead['season']} {lead['team']}", "wins": int(lead["wins"]),
                     "losses": int(lead["losses"])}}


PLAYOFF_STATS = {"per": "PER", "ts_pct": "true shooting", "game_score": "Game Score",
                 "pts_pg": "points a game"}


def playoff_campaigns(params):
    """The best playoff runs (engine/playoff_stats.py), or one player's.

    params: by ("per" default, "ts_pct", "game_score", "pts_pg"), player
    (that player's runs), deep (default True: teams that reached the last
    four, i.e. the conference finals or later; ignored for a player),
    finals (only teams that reached the Finals), season, min_games (8),
    min_mpg (25), limit (10). PER is computed from 1977-78 on.
    """
    from engine import champions
    from engine import playoff_stats as P
    by = params.get("by", "per")
    if by not in PLAYOFF_STATS:
        raise QueryError(f"by should be one of {', '.join(PLAYOFF_STATS)}.")
    with _connect() as conn:
        df = P.ensure(conn)
        names = champions.team_names(conn)
        try:
            champs = dict(conn.execute("SELECT season, team FROM champions"))
        except sqlite3.Error:
            champs = {}
    if df.empty:
        raise QueryError("Playoff games aren't loaded (run seed.py --playoffs).")
    player = _resolve_player(params["player"]) if params.get("player") else None
    q = df
    if player:
        q = q[q["player_id"] == player["id"]]
        if q.empty:
            raise QueryError(f"{player['full_name']} has no playoff games in the database.")
    else:
        q = q[(q["gp"] >= int(params.get("min_games", 8)))
              & (q["min_pg"] >= float(params.get("min_mpg", 25)))]
        if params.get("finals"):
            q = q[q["finals"]]
        elif params.get("deep", True):
            q = q[q["deep_run"]]
    if params.get("season"):
        q = q[q["season"] == params["season"]]
    q = q[q[by].notna()]
    if q.empty:
        raise QueryError("No playoff runs match that" + (
            f" (PER starts in {P.FIRST_PER_SEASON})" if by == "per" else "") + ".")
    q = q.sort_values(by, ascending=False).head(int(params.get("limit", 10)))

    def outcome(r):
        if champs.get(r["season"]) == r["team"]:
            return "won the title"
        if r["finals"]:
            return "lost in the Finals"
        if r["deep_run"]:
            return "lost in the conference finals"
        return "went out earlier"

    def team(r):
        return champions.team_name(names, r["team"], r["season"])

    def line(r):
        return (f"{r['per']:.1f} PER, {r['pts_pg']:.1f} points a game on "
                f"{f'{r.ts_pct:.3f}'.lstrip('0')} true shooting over {int(r['gp'])} games"
                if r["per"] == r["per"] else
                f"{r['pts_pg']:.1f} points a game on {f'{r.ts_pct:.3f}'.lstrip('0')} true shooting "
                f"over {int(r['gp'])} games")

    top = q.iloc[0]
    label = PLAYOFF_STATS[by]
    if player:
        answer = (f"{player['full_name']}'s best playoff run by {label}: {top['season']}, "
                  f"{line(top)}; the {team(top)} {outcome(top)}.")
    else:
        answer = (f"The best playoff run by {label}: {top['player_name']} in {top['season']}, "
                  f"{line(top)}; the {team(top)} {outcome(top)}.")
    rest = q.iloc[1:4]
    if len(rest):
        answer += " Next: " + "; ".join(
            (f"{r['season']}" if player else f"{r['player_name']} {r['season']}")
            + f" ({r[by]:.1f})" if by != "ts_pct" else
            (f"{r['season']}" if player else f"{r['player_name']} {r['season']}")
            + f" ({f'{r.ts_pct:.3f}'.lstrip('0')})"
            for _, r in rest.iterrows()) + "."
    if not player:
        reach = "reached the Finals" if params.get("finals") else "reached the conference finals or later"
        answer += (f" Players on teams that {reach}, 8+ games at 25+ minutes"
                   + (f"; PER since {P.FIRST_PER_SEASON}, when turnovers were first counted" if by == "per" else "")
                   + ".")
    out = q[["season", "player_name", "team", "gp", "per", "ts_pct", "game_score", "pts_pg",
             "reb", "ast"]].copy()
    out["reb"] = (q["reb"] / q["gp"]).round(1)
    out["ast"] = (q["ast"] / q["gp"]).round(1)
    out.insert(3, "result", [outcome(r) for _, r in q.iterrows()])
    out = out.round({"per": 1, "ts_pct": 3, "game_score": 1, "pts_pg": 1})
    out.insert(0, "rank", range(1, len(out) + 1))
    return {"answer": answer, "table": out.reset_index(drop=True),
            "data": {"leader": top["player_name"], "season": top["season"]}}


def advanced_stats(params):
    """Basketball-Reference advanced stats (engine/advanced.py): the best
    seasons by a stat, MVP seasons ranked by one, or a player's career.

    params: stat (one of advanced.STATS, default "per"), player (his career
    total or average, best season, and every season), season, mvp (only
    MVP-winning seasons), ascending, limit (10). League-wide season lists use
    qualified seasons only (advanced.qualified); MVP lists don't need to.
    """
    from engine import advanced as A
    stat = params.get("stat", "per")
    if stat not in A.STATS:
        raise QueryError(f"stat should be one of {', '.join(A.STATS)}.")
    label = A.LABELS[stat]
    with _connect() as conn:
        try:
            df = pd.read_sql("SELECT * FROM advanced", conn)
            mvp = pd.read_sql("SELECT * FROM mvp_seasons", conn)
        except pd.errors.DatabaseError:
            raise QueryError("Advanced stats (PER, Win Shares, BPM) aren't loaded yet: "
                             "run seed.py --advanced with the Kaggle download.")
    with _connect() as conn:
        row = conn.execute("SELECT refreshed_on FROM refresh_log WHERE key = 'advanced_asof'").fetchone()
    asof = pd.Timestamp(row[0]).strftime("%b %-d") if row else None
    fmt = (lambda v: f"{v:.3f}".lstrip("0") if stat in ("ts_pct", "ws_48") else
           f"{v:.1f}%" if stat == "usg_pct" else f"{v:+.1f}" if stat in ("bpm", "obpm", "dbpm")
           else f"{v:.1f}")
    cols = ["season", "player", "team", "age", "g", "mp", stat]
    extra = [c for c in ("per", "ws", "bpm") if c != stat]

    if params.get("player"):
        player = _resolve_player(params["player"])
        mine = df[df["key"] == A.key(player["full_name"])].sort_values("season")
        if mine.empty:
            raise QueryError(f"No advanced stats for {player['full_name']}.")
        if params.get("season"):
            row = mine[mine["season"] == params["season"]]
            if row.empty:
                raise QueryError(f"{player['full_name']} didn't play in {params['season']}.")
            r = row.iloc[0]
            answer = (f"{player['full_name']}'s {label} in {r['season']}: {fmt(r[stat])} "
                      f"({int(r['g'])} games, {int(r['mp']):,} minutes"
                      + (f", as of {asof}" if r["season"] == CURRENT_SEASON and asof else "") + ").")
            return {"answer": answer, "table": row[cols + extra].reset_index(drop=True),
                    "data": {"value": float(r[stat])}}
        valid = mine[mine[stat].notna()]
        if valid.empty:
            raise QueryError(f"No {label} for {player['full_name']}"
                             + (f" (it starts in {A.FIRST_SEASON[stat]})" if stat in A.FIRST_SEASON else "") + ".")
        best = valid.loc[valid[stat].idxmax()]
        if stat in A.CUMULATIVE:
            total = valid[stat].sum()
            everyone = df[df[stat].notna()].groupby("key")[stat].sum().sort_values(ascending=False)
            rank = int((everyone > total).sum()) + 1
            answer = (f"{player['full_name']} has {fmt(total)} career {label}, "
                      f"{_ordinal(rank)} all-time. His best season was {best['season']} "
                      f"({fmt(best[stat])}).")
        else:
            career = (valid[stat] * valid["mp"]).sum() / valid["mp"].sum()
            answer = (f"{player['full_name']}'s career {label} is about {fmt(career)} "
                      f"(seasons weighted by minutes). His best season was {best['season']} "
                      f"({fmt(best[stat])}).")
        answer += " Basketball-Reference's numbers, regular season."
        return {"answer": answer, "table": mine[cols + extra].reset_index(drop=True),
                "data": {"best": best["season"]}}

    pool = df[df[stat].notna()]
    if params.get("mvp"):
        pool = pool.merge(mvp[["season", "bref_id"]], on=["season", "bref_id"])
        scope = "MVP seasons"
    else:
        pool = A.qualified(pool)
        scope = "seasons"
    current = None
    if params.get("season"):
        pool = pool[pool["season"] == params["season"]]
        scope = f"players in {params['season']}"
    else:
        # all-time lists skip the unfinished season; its leader gets a mention
        now = pool[pool["season"] == CURRENT_SEASON]
        pool = pool[pool["season"] != CURRENT_SEASON]
        if len(now):
            current = now.sort_values(stat, ascending=bool(params.get("ascending"))).iloc[0]
    if pool.empty:
        raise QueryError("No seasons match that.")
    asc = bool(params.get("ascending"))
    top = pool.sort_values(stat, ascending=asc).head(int(params.get("limit", 10)))
    r = top.iloc[0]
    word = "lowest" if asc else "best"
    # usage isn't good or bad: "highest" / "lowest", not "best"
    if stat == "usg_pct":
        word = "lowest" if params.get("ascending") else "highest"
    lead = (f"The {word} {label} among {scope}: " if params.get("season") else
            f"The {word} {scope} by {label}: ")
    answer = (lead + f"{r['player']}, {r['season']} ({fmt(r[stat])}). Next: "
              + "; ".join(f"{x['player']} {x['season']} ({fmt(x[stat])})"
                          for _, x in top.iloc[1:4].iterrows()) + ".")
    if current is not None and (current[stat] > r[stat]) != bool(params.get("ascending")):
        answer += (f" This season isn't counted until it ends; {current['player']} is at "
                   f"{fmt(current[stat])} so far" + (f" (as of {asof})" if asof else "") + ".")
    if params.get("season") == CURRENT_SEASON and asof:
        answer += f" As of {asof}."
    if not params.get("mvp"):
        answer += " Seasons with about 1,500+ minutes (scaled to season length)."
    if stat in A.FIRST_SEASON:
        answer += f" {label} starts in {A.FIRST_SEASON[stat]}."
    answer += " Basketball-Reference's numbers."
    out = top[cols + extra].reset_index(drop=True)
    out.insert(0, "rank", range(1, len(out) + 1))
    return {"answer": answer, "table": out.rename(columns={"player": "player_name"}),
            "data": {"leader": r["player"], "value": float(r[stat])}}


def team_schedule(params):
    """A team's next games (engine/schedule.py). params: team, n (default 5)."""
    from engine import schedule as S
    team = params.get("team", "").upper()
    with _connect() as conn:
        games = S.upcoming(conn, days=60, team=team)
    if games.empty:
        raise QueryError("No upcoming games found for that team (the schedule may not be loaded).")
    games = games.head(int(params.get("n", 5)))
    rows = []
    for _, g in games.iterrows():
        home = g["home"] == team
        when = pd.Timestamp(g["start_utc"]).tz_convert("America/New_York")
        rows.append({"date": when.strftime("%a %b %-d"), "time": when.strftime("%-I:%M %p ET"),
                     "opponent": f"{'vs' if home else 'at'} {g['away_name'] if home else g['home_name']}",
                     "arena": g["arena"], "status": g["status_text"], "game_id": g["game_id"],
                     "opp": g["away"] if home else g["home"]})
    first = rows[0]
    me = games.iloc[0]["home_name"] if games.iloc[0]["home"] == team else games.iloc[0]["away_name"]
    live = not first["status"].endswith("ET")
    answer = (f"The {me} {'are playing' if live else 'play next'} {first['opponent']}"
              + (f" ({first['status']})." if live else f", {first['date']} at {first['time']}."))
    if len(rows) > 1:
        answer += " Then: " + "; ".join(f"{r['opponent']} ({r['date']})" for r in rows[1:]) + "."
    table = pd.DataFrame(rows)[["date", "time", "opponent", "arena"]]
    return {"answer": answer, "table": table,
            "data": {"game": f"game-{first['game_id']}", "next": first["opp"]}}


def team_matchup(params):
    """Two teams: a preview if they play in the next two weeks, else their
    history (engine/preview.py). params: teams ([abbr, abbr])."""
    from engine import champions, preview as PV, schedule as S
    teams = [t.upper() for t in (params.get("teams") or [])][:2]
    if len(teams) < 2:
        raise QueryError("Name two teams.")
    a, b = teams
    with _connect() as conn:
        sched = S.upcoming(conn, days=14)
        game = sched[((sched["home"] == a) & (sched["away"] == b)) | ((sched["home"] == b) & (sched["away"] == a))]
        tg = pd.read_sql("SELECT team, team_id FROM team_games WHERE season = ? GROUP BY team",
                         conn, params=[CURRENT_SEASON])
        ids = dict(zip(tg["team"], tg["team_id"]))
        if a not in ids or b not in ids:
            raise QueryError("Couldn't find both teams this season.")
        names = champions.team_names(conn)
        h2h = PV.head_to_head(conn, ids[a], ids[b])
        art = PV.build(conn, game.iloc[0]) if len(game) else None
    name = lambda t: champions.team_name(names, t, CURRENT_SEASON)
    if params.get("focus") == "factor":
        # one factor, the first team's offense against the second's defense
        k = params.get("factor")
        if k not in PV.FACTORS:
            raise QueryError("Unknown factor.")
        with _connect() as conn:
            prof = PV.team_profiles(conn)
        if a not in prof.index or b not in prof.index:
            raise QueryError("Not enough games this season to compare them.")
        short = {t: name(t).split()[-1] for t in (a, b)}
        answer = PV.factor_text(prof, a, b, k, short)
        from engine import team_profile as TP
        with _connect() as conn2:
            rep = TP.team_report(conn2, a)
        bt = TP.battle(rep, TP.FACTOR_BATTLE.get(k))
        if bt:
            answer += f" The {short[a]} are {TP.record_text(bt)}."
        if art:
            answer += f" They play {art['time']}."
        label = PV.FACTOR_WORDS[k]
        fmt = (lambda v: f"{v:.3f}") if k == "ft_rate" else PV._pct
        rows = [{"side": f"{short[a]} offense", "value": fmt(prof.loc[a, f"off_{k}"]),
                 "rank": int(prof.loc[a, f"off_{k}_rank"])},
                {"side": f"{short[b]} defense", "value": fmt(prof.loc[b, f"def_{k}"]),
                 "rank": int(prof.loc[b, f"def_{k}_rank"])},
                {"side": f"{short[b]} offense", "value": fmt(prof.loc[b, f"off_{k}"]),
                 "rank": int(prof.loc[b, f"off_{k}_rank"])},
                {"side": f"{short[a]} defense", "value": fmt(prof.loc[a, f"def_{k}"]),
                 "rank": int(prof.loc[a, f"def_{k}_rank"])}]
        return {"answer": answer, "table": pd.DataFrame(rows).rename(columns={"value": label}),
                "data": {"game": art["id"] if art else None}}
    if params.get("focus") == "stats":
        # "Mavericks vs 76ers key stats": this season's four factors, side by side
        with _connect() as conn:
            prof = PV.team_profiles(conn)
        if a not in prof.index or b not in prof.index:
            raise QueryError("Not enough games this season to compare them.")
        short = {t: name(t).split()[-1] for t in (a, b)}
        lines, rows, chart = PV.key_stats(prof, a, b, short)
        answer = " ".join(lines)
        if art:
            answer += f" They play {art['time']}."
        return {"answer": answer, "table": pd.DataFrame(rows),
                "data": {"chart": chart, "game": art["id"] if art else None}}
    if h2h.empty:
        raise QueryError(f"The {name(a)} and {name(b)} have never met.")
    aw = int((h2h["wl_a"] == "W").sum())
    bw = len(h2h) - aw
    lead = (f"the {name(a)} lead {aw}-{bw}" if aw > bw else f"the {name(b)} lead {bw}-{aw}"
            if bw > aw else f"it's even, {aw}-{bw}")
    answer = (f"The {name(a)} and {name(b)} have met {len(h2h):,} times in the regular season "
              f"since {h2h['season'].min()}; {lead}.")
    this = h2h[h2h["season"] == CURRENT_SEASON]
    if len(this):
        tw = int((this["wl_a"] == "W").sum())
        answer += f" This season: {name(a)} {tw}-{len(this) - tw}."
    if art:
        answer += f" Next: {art['title']}, {art['time']}."
    last = h2h.head(10).copy()
    table = pd.DataFrame({
        "game_date": pd.to_datetime(last["game_date"]).dt.strftime("%Y-%m-%d"),
        "season": last["season"],
        "winner": [champions.team_name(names, r["team_a"] if r["wl_a"] == "W" else r["team_b"], r["season"])
                   for _, r in last.iterrows()],
        "score": [f"{int(max(r.pts_a, r.pts_b))}-{int(min(r.pts_a, r.pts_b))}" for r in last.itertuples()],
    })
    return {"answer": answer, "table": table,
            "data": {"game": art["id"] if art else None, "wins": aw, "losses": bw}}


def player_h2h(params):
    """Two players' games against each other (engine/preview.py):
    each one's team record and averages, regular season and playoffs."""
    from engine import preview as PV
    names = params.get("players") or []
    if len(names) != 2:
        raise QueryError("Name two players.")
    a, b = (_resolve_player(n) for n in names)
    with _connect() as conn:
        reg, po = PV.player_vs_player(conn, a["id"], b["id"])
    if reg.empty and po.empty:
        raise QueryError(f"{a['full_name']} and {b['full_name']} never played against each other.")
    la, lb = a["full_name"].split()[-1], b["full_name"].split()[-1]

    def line(df, label):
        w = int((df["wl_a"] == "W").sum())
        return (f"{label}: {la}'s teams are {w}-{len(df) - w} in {len(df)} games; "
                f"{la} averages {df['pts_a'].mean():.1f} points, {df['reb_a'].mean():.1f} rebounds, "
                f"{df['ast_a'].mean():.1f} assists, {lb} {df['pts_b'].mean():.1f}, "
                f"{df['reb_b'].mean():.1f}, {df['ast_b'].mean():.1f}.")
    parts = []
    if len(reg):
        parts.append(line(reg, "Regular season"))
    if len(po):
        parts.append(line(po, "Playoffs"))
    both = pd.concat([reg.assign(kind="regular"), po.assign(kind="playoffs")])
    both["date"] = pd.to_datetime(both["game_date_a"], format="mixed")
    both = both.sort_values("date", ascending=False).head(15)
    table = pd.DataFrame({
        "game_date": both["date"].dt.strftime("%Y-%m-%d"), "type": both["kind"],
        "matchup": both["matchup_a"], "wl": both["wl_a"],
        f"{la.lower()}_pts": both["pts_a"], f"{lb.lower()}_pts": both["pts_b"]})
    return {"answer": " ".join(parts), "table": table.reset_index(drop=True),
            "data": {"games": len(reg), "playoff_games": len(po)}}


def compare_shots(params):
    """Where two players shoot and how well, from their shot charts
    (engine/shots.py): in five broad zones, each one's share of shots and
    points per shot, against a league-average shooter from the same spots.
    The web app draws it as a zone map (who scores more per shot where) and
    paired bars (who shoots there more, who shoots there better).

    params: players, season (one season; without it, each one's career since
    1996-97, fetched a season at a time the first time and kept).
    """
    from engine import shots as S
    names = params.get("players") or []
    if len(names) < 2:
        raise QueryError("Name two players.")
    season = params.get("season")
    if season and season < S.FIRST_SHOT_SEASON:
        raise QueryError(f"Shot charts start in {S.FIRST_SHOT_SEASON}.")
    people = []
    for n in names[:2]:
        people.append((_resolve_player(n), season))
    try:
        with _connect() as conn:
            chart = S.compare(conn, *people)
    except S.NoShots:
        raise QueryError("No shot chart for one of them"
                         + (f" in {season}" if season else "") + " in the database.")
    rows = []
    for r in chart["areas"]:
        for p, share, pps, fga in ((chart["players"][0], r["a_share"], r["a_pps"], r["a_fga"]),
                                   (chart["players"][1], r["b_share"], r["b_pps"], r["b_fga"])):
            rows.append({"spot": r["area"], "player": p["name"], "fga": fga, "share": share, "pps": pps})
    return {"answer": chart["text"], "table": pd.DataFrame(rows),
            "data": {"season": season, "chart": chart}}


def record_by_opponent(params):
    """A player's teams' record against every franchise (all its names: the
    Sonics count as the Thunder), regular season and playoffs separately.

    params: player, sort ("losses" default, "wins", "worst" = lowest win
    rate with 20+ games, "best"), limit (10).
    """
    from engine import champions
    player = _resolve_player(params.get("player"))
    sort = params.get("sort", "losses")
    with _connect() as conn:
        ensure_player(conn, player)
        tg = pd.read_sql("SELECT season, team, team_id FROM team_games GROUP BY season, team", conn)
        names = champions.team_names(conn)
        frames = {}
        for kind, table in (("regular", "games"), ("playoffs", "playoff_games")):
            try:
                frames[kind] = pd.read_sql(f"SELECT season_id, matchup, wl FROM {table} WHERE player_id = ?",
                                           conn, params=[player["id"]])
            except pd.errors.DatabaseError:
                frames[kind] = pd.DataFrame(columns=["season_id", "matchup", "wl"])
    # any abbreviation a franchise has used -> its team id -> today's abbreviation
    latest = tg.sort_values("season").groupby("team_id")["team"].last()
    to_id = dict(zip(tg["team"], tg["team_id"]))
    current = lambda abbr: latest.get(to_id.get(abbr), abbr)

    def tally(df):
        if df.empty:
            return pd.DataFrame(columns=["opp", "w", "l"])
        df = df.assign(opp=df["matchup"].str[-3:].map(current))
        return (df.assign(w=df["wl"].eq("W"), l=df["wl"].eq("L"))
                  .groupby("opp", as_index=False)[["w", "l"]].sum())
    reg, po = tally(frames["regular"]), tally(frames["playoffs"])
    if reg.empty:
        raise QueryError(f"No games stored for {player['full_name']}.")
    t = reg.merge(po, on="opp", how="left", suffixes=("", "_po")).fillna(0)
    for c in ("w", "l", "w_po", "l_po"):
        t[c] = t[c].astype(int)
    t["gp"] = t["w"] + t["l"]
    t["win_pct"] = (t["w"] / t["gp"]).round(3)
    t["team_name"] = [champions.team_name(names, o, CURRENT_SEASON) for o in t["opp"]]
    t["l_all"] = t["l"] + t["l_po"]
    t["w_all"] = t["w"] + t["w_po"]
    # "lose the most to" counts every game, playoffs included
    key = {"losses": (["l_all", "l"], False), "wins": (["w_all", "w"], False),
           "worst": (["win_pct"], True), "best": (["win_pct"], False)}[sort]
    pool = t[t["gp"] >= 20] if sort in ("worst", "best") else t
    pool = pool.sort_values(key[0], ascending=key[1])
    top = pool.iloc[0]
    name, last = player["full_name"], player["full_name"].split()[-1]
    rec = lambda r: f"{int(r['w'])}-{int(r['l'])}"
    po_rec = lambda r: f"{int(r['w_po'])}-{int(r['l_po'])}"
    if sort == "losses":
        answer = (f"{name}'s teams have lost to the {top['team_name']} more than anyone: "
                  f"{int(top['l_all'])} times, {int(top['l'])} in the regular season ({rec(top)})")
        if top["w_po"] + top["l_po"]:
            answer += f" and {int(top['l_po'])} in the playoffs ({po_rec(top)})"
        answer += "."
    elif sort == "wins":
        answer = (f"{name}'s teams have beaten the {top['team_name']} more than anyone: "
                  f"{int(top['w_all'])} times, {int(top['w'])} in the regular season ({rec(top)})"
                  + (f" and {int(top['w_po'])} in the playoffs ({po_rec(top)})" if top["w_po"] + top["l_po"] else "") + ".")
    else:
        answer = (f"{last}'s {'worst' if sort == 'worst' else 'best'} record against any team (20+ games): "
                  f"{rec(top)} ({f'{top.win_pct:.3f}'.lstrip('0')}) against the {top['team_name']}.")
    if sort == "losses":
        playoff_worst = t[t["l_po"] > 0].sort_values("l_po", ascending=False)
        if len(playoff_worst) and playoff_worst.iloc[0]["opp"] != top["opp"]:
            p = playoff_worst.iloc[0]
            answer += f" In the playoffs alone, it's the {p['team_name']} ({po_rec(p)})."
        worst = t[t["gp"] >= 20].sort_values("win_pct").iloc[0]
        answer += (f" By win rate, his toughest opponent is the {worst['team_name']} "
                   f"({rec(worst)}, {f'{worst.win_pct:.3f}'.lstrip('0')}).")
    total = "w_all" if sort == "wins" else "l_all"
    out = pool.head(int(params.get("limit", 10)))[["team_name", "gp", "w", "l", "win_pct", "w_po", "l_po", total]]
    out = out.rename(columns={"team_name": "opponent", "w_po": "playoff_w", "l_po": "playoff_l",
                              "l_all": "total_losses", "w_all": "total_wins"})
    return {"answer": answer, "table": out.reset_index(drop=True),
            "data": {"opponent": top["team_name"]}}


def defense(params):
    """Defense: a player's (steals, blocks and defensive rebounds a game from
    the box scores; Basketball-Reference's defensive Win Shares and defensive
    Box Plus/Minus; DPOY and All-Defensive teams), or the best defenders.

    params: player (his this season, or career with career=True, or a season),
    or kind "season" (best defenders this season or in a season: defensive
    BPM, 500+ minutes), "seasons" (best defensive seasons ever: defensive
    BPM, qualified, from 1973-74), "all_time" (career defensive Win Shares).
    """
    from engine import advanced as A
    with _connect() as conn:
        try:
            adv = pd.read_sql("SELECT season, player, bref_id, key, team, g, mp, dws, dbpm FROM advanced", conn)
        except pd.errors.DatabaseError:
            adv = pd.DataFrame()
        row = conn.execute("SELECT refreshed_on FROM refresh_log WHERE key = 'advanced_asof'").fetchone()
        try:
            awards = pd.read_sql("SELECT player_id, player_name, award FROM player_awards "
                                 "WHERE award IN ('dpoy', 'all_defensive')", conn)
        except pd.errors.DatabaseError:
            awards = pd.DataFrame(columns=["player_id", "player_name", "award"])
    asof = pd.Timestamp(row[0]).strftime("%b %-d") if row else None
    def honors_text(pid):
        mine = awards[awards["player_id"] == pid]
        d, a = int((mine["award"] == "dpoy").sum()), int((mine["award"] == "all_defensive").sum())
        bits = ([f"{d} Defensive Player of the Year award{'s' if d != 1 else ''}"] if d else []) + \
               ([f"{a} All-Defensive team{'s' if a != 1 else ''}"] if a else [])
        return " and ".join(bits)

    if params.get("player"):
        player = _resolve_player(params["player"])
        career = params.get("career")
        season = None if career else (params.get("season") or CURRENT_SEASON)
        p = dict(params, player=player["full_name"])
        p.pop("career", None)
        if season:
            p["season"] = season
        _, games = _player_games(p)
        g = len(games)
        line = (f"{games['stl'].mean():.1f} steals, {games['blk'].mean():.1f} blocks and "
                f"{games['dreb'].mean():.1f} defensive rebounds a game over {g:,} games")
        scope = "career" if career else season
        answer = f"{player['full_name']} ({scope}): {line}."
        mine = adv[adv["key"] == A.key(player["full_name"])] if len(adv) else adv
        if len(mine):
            if career:
                dws = mine["dws"].sum()
                rank = int((adv.groupby("key")["dws"].sum() > dws).sum()) + 1
                bpm = (mine["dbpm"] * mine["mp"]).sum() / mine.loc[mine["dbpm"].notna(), "mp"].sum() \
                    if mine["dbpm"].notna().any() else None
                answer += (f" {dws:.1f} career defensive Win Shares, {_ordinal(rank)} all-time"
                           + (f"; defensive Box Plus/Minus about {bpm:+.1f} (minutes-weighted)" if bpm is not None else "")
                           + ".")
            else:
                r = mine[mine["season"] == season]
                if len(r):
                    r = r.iloc[0]
                    answer += (f" Defensive Box Plus/Minus {r['dbpm']:+.1f}, defensive Win Shares {r['dws']:.1f}"
                               + (f" (Basketball-Reference, as of {asof})" if season == CURRENT_SEASON and asof else
                                  " (Basketball-Reference)") + ".")
        hon = honors_text(player["id"])
        if hon:
            answer += f" Career honors: {hon}."
        table = pd.DataFrame([{"stat": "Steals a game", "value": round(float(games["stl"].mean()), 1)},
                              {"stat": "Blocks a game", "value": round(float(games["blk"].mean()), 1)},
                              {"stat": "Defensive rebounds a game", "value": round(float(games["dreb"].mean()), 1)}])
        return {"answer": answer, "table": table, "data": {}}

    if params.get("team"):
        # a team's defense this season: points allowed per 100 possessions and
        # the four factors on defense, each ranked 1-30 (engine/preview.py)
        from engine import champions, preview as PV
        abbr = params["team"].upper()
        with _connect() as conn:
            prof = PV.team_profiles(conn)
            name = champions.team_name(champions.team_names(conn), abbr, CURRENT_SEASON)
        if abbr not in prof.index:
            raise QueryError("No games for that team this season.")
        t = prof.loc[abbr]
        o = lambda r: _ordinal(int(r))
        answer = (f"The {name} allow {t['drtg']:.1f} points per 100 possessions this season, "
                  f"{o(t['drtg_rank'])} in the NBA. Opponents shoot {t['def_efg']:.1%} effective FG% "
                  f"against them ({o(t['def_efg_rank'])}), turn it over on {t['def_tov_pct']:.1%} of "
                  f"possessions ({o(t['def_tov_pct_rank'])}), grab {t['def_orb_pct']:.1%} of their misses "
                  f"({o(t['def_orb_pct_rank'])}) and make {t['def_ft_rate']:.3f} free throws per shot "
                  f"({o(t['def_ft_rate_rank'])}). Ranks: 1st is the best defense.")
        table = pd.DataFrame([
            {"stat": "Points allowed per 100 possessions", "value": round(float(t["drtg"]), 1), "rank": int(t["drtg_rank"])},
            {"stat": "Opponent effective FG%", "value": f"{t['def_efg']:.1%}", "rank": int(t["def_efg_rank"])},
            {"stat": "Opponent turnover rate", "value": f"{t['def_tov_pct']:.1%}", "rank": int(t["def_tov_pct_rank"])},
            {"stat": "Opponent offensive rebounding", "value": f"{t['def_orb_pct']:.1%}", "rank": int(t["def_orb_pct_rank"])},
            {"stat": "Opponent free throws per shot", "value": f"{t['def_ft_rate']:.3f}", "rank": int(t["def_ft_rate_rank"])}])
        return {"answer": answer, "table": table, "data": {}}
    if adv.empty:
        raise QueryError("Advanced stats aren't loaded (seed.py --advanced).")
    kind = params.get("kind", "season")
    limit = int(params.get("limit", 10))
    if kind == "all_time":
        car = adv.groupby(["key"]).agg(player=("player", "last"), dws=("dws", "sum"), g=("g", "sum")).reset_index()
        car = car.sort_values("dws", ascending=False).head(limit)
        top = car.iloc[0]
        answer = (f"By career defensive Win Shares, {top['player']} is the best defender ever ({top['dws']:.1f}). "
                  "Next: " + "; ".join(f"{r.player} ({r.dws:.1f})" for r in car.iloc[1:4].itertuples()) + ". "
                  "Win Shares reward long careers on good defensive teams; Basketball-Reference's numbers.")
        out = car[["player", "dws", "g"]].rename(columns={"player": "player_name"})
    else:
        season = params.get("season") or (CURRENT_SEASON if kind == "season" else None)
        pool = adv[adv["dbpm"].notna()]
        if season:
            pool = pool[(pool["season"] == season) & (pool["mp"] >= 500)]
            label = f"in {season}" + (f" (as of {asof}, 500+ minutes)" if season == CURRENT_SEASON and asof else " (500+ minutes)")
        else:
            pool = A.qualified(pool[pool["season"] != CURRENT_SEASON])
            label = "in any season since 1973-74 (qualified seasons)"
        if pool.empty:
            raise QueryError("No defensive numbers for that season.")
        pool = pool.sort_values("dbpm", ascending=False).head(limit)
        top = pool.iloc[0]
        answer = (f"The best defender {label} by defensive Box Plus/Minus: {top['player']}"
                  + ("" if season else f" in {top['season']}") + f" ({top['dbpm']:+.1f}). Next: "
                  + "; ".join(f"{r.player}" + ("" if season else f" {r.season}") + f" ({r.dbpm:+.1f})"
                              for r in pool.iloc[1:4].itertuples()) + ".")
        out = pool[["season", "player", "team", "g", "mp", "dbpm", "dws"]].rename(columns={"player": "player_name"})
    out.insert(0, "rank", range(1, len(out) + 1))
    return {"answer": answer, "table": out.reset_index(drop=True), "data": {}}


def trade(params):
    """A trade, broken down (engine/trades.py): what each team gets, each
    team's weak spots and whether the deal helps, the main players straight
    up, and the picks. Two- or three-team deals.

    params: text (the trade as reported) or players (names in a deal read from
    the news: "grade the Aaron Gordon trade"); a deal from the news has its
    breakdown ready, built when the reports came in.
    """
    from engine import trades as T
    with _connect() as conn:
        deal = T.parse(params["text"]) if params.get("text") else None
        ready = None
        if deal:
            deal = T.store(conn, deal)
            _, ready = T.find(conn, [m["player"] for m in deal["moves"]][:1])
        elif params.get("players"):
            deal, ready = T.find(conn, params["players"])
        if not deal:
            raise QueryError("I couldn't read that trade. Try it the way it's reported: "
                             "\"the Nuggets are trading Aaron Gordon to the Clippers for Rui Hachimura\".")
        if ready:
            return {"answer": ready["answer"], "table": pd.DataFrame(ready["table"]),
                    "data": {"trade": deal, "chart": ready["chart"]}}
        out = T.analyze(conn, deal)
    return {"answer": out["answer"], "table": out["table"], "data": {"trade": deal, "chart": out["chart"]}}


def team_profile(params):
    """A team's background this season (engine/team_profile.py): what it's
    good and bad at (ranks), and which battles decide its games (its record
    when it wins or loses each, against how much that battle usually matters).

    params: team.
    """
    from engine import champions, team_profile as TP
    team = params.get("team", "").upper()
    with _connect() as conn:
        rep = TP.team_report(conn, team)
        name = champions.team_name(champions.team_names(conn), team, CURRENT_SEASON)
    if not rep:
        raise QueryError("No games for that team this season.")
    nick = name.split()[-1]
    w, l = rep["record"]
    lst = lambda items: ", ".join(f"{k} ({_ordinal(r)})" for k, r in items[:-1]) + \
        (" and " if len(items) > 1 else "") + (f"{items[-1][0]} ({_ordinal(items[-1][1])})" if items else "")
    parts = []
    if rep["strengths"] and rep["weaknesses"]:
        parts.append(f"The {nick} ({w}-{l}) are best at {lst(rep['strengths'])} and struggle with "
                     f"{lst(rep['weaknesses'])}.")
    elif rep["strengths"]:
        parts.append(f"The {nick} ({w}-{l}) are best at {lst(rep['strengths'])}, with no bottom-six weak spot.")
    elif rep["weaknesses"]:
        parts.append(f"The {nick} ({w}-{l}) aren't top six in anything and struggle with {lst(rep['weaknesses'])}.")
    else:
        parts.append(f"The {nick} ({w}-{l}) are in the middle of the league across the board.")
    why = rep["why"]
    if why:
        # shooting decides most teams' games; anything else is worth saying so
        lead = "Like most teams, their" if why["key"] == "efg" else "Unlike most teams (shooting decides most), their"
        parts.append(f"{lead} games turn on {why['label']}: {TP.record_text(why)}.")
    try:
        with _connect() as conn3:
            pv = TP.point_values(TP.game_factors(conn3), team)
    except Exception:
        pv = None
    if pv:
        names = {"efg": "shooting", "tov": "turnovers", "orb": "rebounding", "ftr": "free throws"}
        order = sorted(pv["factors"].items(), key=lambda kv: -kv[1]["total"])
        parts.append("In points a game against an average team: " + ", ".join(
            f"{names[k]} {v['total']:+.1f}" for k, v in order) + f" (actual margin {pv['margin']:+.1f}).")
    d = rep["distinct"]
    if d:
        parts.append(f"{d['label'].capitalize()} {TP.verb(d['label'], 'matters', 'matter')} more for them "
                     f"than for most teams: {TP.record_text(d)}.")
    for b in rep["shrug"][:1]:
        (w2, l2) = b["lost"]
        parts.append(f"{b['label'].capitalize()} {TP.verb(b['label'], 'hasn’t', 'haven’t')} hurt them: "
                     f"they're {w2}-{l2} even when they lose that battle.")
    rows = []
    for b in rep["battles"]:
        rows.append({"battle": b["label"], "when_won": f"{b['won'][0]}-{b['won'][1]}",
                     "when_lost": f"{b['lost'][0]}-{b['lost'][1]}",
                     "win_pct_won": None if b["win_pct_won"] is None else round(b["win_pct_won"], 3),
                     "league": round(b["league_win_pct"], 3)})
    ranks = pd.DataFrame([{"area": k, "rank": r} for k, r in sorted(rep["ranks"].items(), key=lambda kv: kv[1])])
    return {"answer": " ".join(parts), "table": pd.DataFrame(rows),
            "data": {"ranks": ranks.to_dict("records")}}


def playoffs_unsupported(params):
    raise QueryError("That question works for the regular season only so far; playoff games aren't "
                     "covered for it. Playoff runs are: try \"LeBron's best playoff run\".")


def ambiguous(params):
    """A surname several players share and none dominates ("Herro vs Murray"):
    ask which one rather than guess."""
    options = params.get("options") or []
    named = options[:3]
    choice = ", ".join(named[:-1]) + f" or {named[-1]}" if len(named) > 1 else (named[0] if named else "")
    raise QueryError(f"Which {params.get('name', 'player')} do you mean: {choice}? "
                     "Ask again with the full name.")


HANDLERS = {
    "ambiguous": ambiguous,
    "playoffs_unsupported": playoffs_unsupported,
    "injuries": injuries,
    "shooting": shooting,
    "playmaking": playmaking,
    "team_form": team_form,
    "breakout": breakout,
    "availability": availability,
    "usage": usage,
    "coach": coach,
    "projection": projection,
    "team_record": team_record,
    "playoff_campaigns": playoff_campaigns,
    "advanced_stats": advanced_stats,
    "team_schedule": team_schedule,
    "team_matchup": team_matchup,
    "player_h2h": player_h2h,
    "compare_shots": compare_shots,
    "record_by_opponent": record_by_opponent,
    "defense": defense,
    "trade": trade,
    "team_profile": team_profile,
    "rebounding": rebounding,
    "age": age,
    "big_game": big_game,
    "shot_value": shot_value,
    "all_time": all_time,
    "all_nba": all_nba,
    "best_season": best_season,
    "best_games": best_games,
    "game_count": game_count,
    "player_averages": player_averages,
    "league_leaders": league_leaders,
    "discipline": discipline,
    "career_stat": career_stat,
    "compare_players": compare_players,
    "compare_at_age": compare_at_age,
    "record": record,
    "streak": streak,
    "recent_games": recent_games,
}


def follow_query(category, query, question=None):
    """Run the handler for an intent category on a dict of structured params.
    `question` is only used to log failures in the user's own words."""
    handler = HANDLERS.get(category)
    if handler is None:
        _log_failed(category, query, question)
        return {"category": category, "table": None, "data": {}, "error": True,
                "answer": "Sorry, we're not capable of answering that."}
    try:
        result = handler(query or {})
    except QueryError as e:
        _log_failed(category, query, question, str(e))
        return {"category": category, "answer": str(e), "table": None, "data": {},
                "error": True}
    return {"category": category, **result}
