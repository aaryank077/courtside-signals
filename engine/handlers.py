"""Query handlers for the five intent categories.

Each handler takes a dict of structured params (the LLM intent classifier will
fill these in later) and returns a dict:

    {"category": str, "answer": str, "analysis": str, "table": DataFrame | None, "data": dict}

"answer" is one short sentence with the stat asked for; "analysis" is the
context shown by the table (handlers return it as a list of sentences).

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
from functools import lru_cache
from pathlib import Path

import numpy as np
import re

import pandas as pd
from nba_api.stats.static import players

from schema import DB_PATH
from engine.fetch import (birthdate, ensure_all_time_leaders, ensure_league_stats,
                          ensure_player, season_totals)
from engine.vocab import CURRENT_SEASON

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


@lru_cache(maxsize=20_000)      # every question compares against all 5,000 players' names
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


def _dates(col):
    """Game dates as timestamps. The games table writes "Dec 23, 2026"; naming
    that format is many times faster than working each date out."""
    try:
        return pd.to_datetime(col, format="%b %d, %Y")
    except ValueError:
        return pd.to_datetime(col, format="mixed")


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
    dates = _dates(df["game_date"])
    df = df[(dates >= window[0]) & (dates < window[1])]
    if df.empty:
        raise QueryError(f"{player['full_name']} played no NBA games{_describe_filters(params)}.")
    return df


def _apply_situation(df, player, params):
    """Only his games against winning teams, in December, on back-to-backs...
    (params["filters"], found on his teams' games). df needs game_id, which goes."""
    if params.get("filters"):
        from engine import team_facts
        with _connect() as conn:
            t = team_facts.box(conn)
        kept, params["_situation"] = team_facts.narrow(t[t["game_id"].isin(set(df["game_id"]))], params["filters"], t)
        here = set(zip(kept["game_id"], kept["team"]))
        df = df[[(g, m[:3]) in here for g, m in zip(df["game_id"], df["matchup"])]]
        if df.empty:
            raise QueryError(f"No {player['full_name']} games{_describe_filters(params)}.")
    return df.drop(columns="game_id")


def _apply_dates(df, params):
    """Only games from params["since"] / before params["until"] (ISO dates).
    since = "trade": from his first game with his current team (the date is
    written back into params for the answer's wording)."""
    if not (params.get("since") or params.get("until")) or df.empty:
        return df
    d = _dates(df["game_date"])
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
        parts.append(f"since joining the {_nick(params['_trade_team'])} on {_date_text(params['since'])}")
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
        parts.append(f"for the {_nick(params['team'])}")
    if params.get("opponent"):
        parts.append(f"vs the {_nick(params['opponent'])}")
    if params.get("home_away"):
        parts.append("at home" if params["home_away"] == "home" else "on the road")
    if params.get("result"):
        parts.append("in wins" if params["result"] == "W" else "in losses")
    if params.get("_situation"):
        parts.append(params["_situation"].strip())
    if params.get("season"):
        parts.append(_when(params["season"]))
    return (" " + " ".join(parts)) if parts else ""


# ---------------------------------------------------------------- wording
#
# "answer" is the headline: one short sentence with just the stat asked for.
# Everything else (sample size, who's next, caveats) goes in "analysis", a list
# of short sentences the page shows by the table. No numbers in parentheses,
# and the current season is "this season".

def _when(season):
    """'this season', or 'in 2015-16'."""
    return "this season" if season == CURRENT_SEASON else f"in {season}"


def plain_season(text):
    """The current season's label as words, wherever it's left in a sentence."""
    if CURRENT_SEASON not in (text or ""):
        return text
    text = re.sub(rf"\bThe {CURRENT_SEASON} (?=[A-Z])", "This season's ", text)
    text = re.sub(rf"\b(?:in|during) {CURRENT_SEASON}(?: so far)?\b", "this season", text)
    text = re.sub(rf"\b{CURRENT_SEASON}\b", "this season", text)
    return text[0].upper() + text[1:]


def _nick(abbr):
    """'LAL' -> 'Lakers' (an abbreviation we don't know stays as it is)."""
    from engine.vocab import TEAMS
    abbr = abbr.upper()
    if abbr not in TEAMS:
        return abbr
    return " ".join(w[0].upper() + w[1:] for w in TEAMS[abbr][0].split())


def _and(items):
    """'a', 'a and b', 'a, b and c'."""
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + f" and {items[-1]}" if items else ""


def _possessive(name):
    return name + ("'" if name.endswith("s") else "'s")


def _rate(p):
    """'.714'"""
    return f"{p:.3f}".lstrip("0") if p == p else "n/a"


def _stat_text(stat, value):
    """'30.1 PPG', '45.4 FG%'."""
    label = STAT_LABELS.get(stat, stat.upper())
    if stat in PCT_STATS or stat == "ts_pct":
        return f"{'n/a' if pd.isna(value) else f'{value * 100:.1f}'} {label}"
    return f"{_fmt(stat, value)} {label}"


def _stat_line(averages):
    return _and(_stat_text(s, v) for s, v in averages.items())


def _averaged(season):
    return "is averaging" if season == CURRENT_SEASON else "averaged"


def _spot(row):
    """'Mid-Range, right side' from a zone row ("Right Side(R)")."""
    side = row["zone_area"].split("(")[0].strip().lower()
    return row["zone_basic"] + ("" if "Corner" in row["zone_basic"] else f", {side}")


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
    minimums = [f"{v}+ {STAT_WORDS.get(k, k)}" for k, v in (params.get("min") or {}).items()]
    if params.get("min_games"):
        minimums.append(f"{params['min_games']}+ games")
    word = "lowest" if params.get("ascending") else "best"
    value = f"{best[rank_col] * 100:.1f}%" if stat in PCT_STATS else _fmt(stat, best[rank_col])
    answer = f"{player['full_name']}'s {word} season by {label} was {best['season']}, at {value}."
    detail = f"That's over {int(best['gp'])} games"
    if stat in PCT_STATS:
        made, att = PCT_STATS[stat]
        detail = f"He made {int(best[made]):,} of {int(best[att]):,} in {int(best['gp'])} games"
    analysis = [detail + "."]
    if minimums:
        analysis.append(f"Only seasons with {_and(minimums)} count.")

    columns = ["season", "gp", rank_col] + ([*PCT_STATS[stat]] if stat in PCT_STATS else [stat])
    return {"answer": answer, "analysis": analysis,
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

    df["game_date"] = _dates(df["game_date"])
    df = df.sort_values("game_date", ascending=False).reset_index(drop=True)   # latest first
    df["game_date"] = df["game_date"].dt.strftime("%Y-%m-%d")
    df.insert(1, "season", df.pop("season_id").map(_season_label))

    po = " playoff" if params.get("playoffs") else ""
    answer = (f"{player['full_name']} has {len(df)}{po} game{'' if len(df) == 1 else 's'} with {cond_text}"
              f"{_describe_filters(params)}.")
    return {"answer": answer, "analysis": [f"That's out of {total:,}{po} game{'' if total == 1 else 's'}."],
            "table": df, "data": {"count": len(df), "games": total}}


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
            f"SELECT game_id, game_date, season_id, matchup, wl, {', '.join(cols)} "
            f"FROM games WHERE {where}", conn, params=args)
    if df.empty:
        raise QueryError(f"No {player['full_name']} games{_describe_filters(params)} "
                         "in the database.")
    df = _apply_situation(df, player, params)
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

    df["game_date"] = _dates(df["game_date"])
    df = df.sort_values("game_date", ascending=False).reset_index(drop=True)   # latest first
    df["game_date"] = df["game_date"].dt.strftime("%Y-%m-%d")
    df.insert(1, "season", df.pop("season_id").map(_season_label))
    shown = [s for s in stats if s not in PCT_STATS] or ["pts"]

    summary = _stat_line(averages)
    scope = _describe_filters(params) or " in his career"
    games = f"{len(df):,} game{'' if len(df) == 1 else 's'}"
    answer = f"{player['full_name']} {_averaged(params.get('season'))} {summary}{scope}."
    analysis = [f"That's over {games}."]
    counted = [s for s in stats if s in COUNTING_STATS]
    if params.get("totals") and counted:
        # "how many total points did LeBron score in 2019-20?": the sum; the average goes below
        sums = _and(f"{int(totals[s]):,} {STAT_WORDS.get(s, 'minutes' if s == 'min' else s)}" for s in counted)
        answer = f"{player['full_name']} had {sums}{scope}."
        analysis = [f"That's {summary} over {games}."]
    if _age_window(player, params) is not None:
        seasons = sorted(set(df["season"]))
        analysis.append(f"Covers {_span(seasons[0], seasons[-1])}"
                        + (", birthday to birthday" if params.get("age") is not None and len(seasons) > 1 else "") + ".")
    return {"answer": answer, "analysis": analysis,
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
        label = ({"W": "in wins", "L": "in losses", "home": "at home", "away": "on the road"}.get(value)
                 or _when(value))
        if df is None or df.empty:
            parts.append(f"no games {label}")
            continue
        avg = _averages(df, stats)
        parts.append(f"{_stat_line(avg)} {label}")
        rows.append({"season" if key == "season" else "games_in" if key == "result" else "where":
                     value if key == "season" else label, "games": len(df),
                     **{s: round(float(v), 3) for s, v in avg.items()}})
    if not rows:
        raise QueryError("No games for either side of that comparison in the database.")
    name = player["full_name"] if player else params["player"]
    other = {k: v for k, v in params.items() if k not in ("split", key)}
    answer = f"{name} averaged " + ", vs. ".join(parts) + f"{_describe_filters(other)}."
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
    return {"answer": f"{player['full_name']} is {years}.", "analysis": [f"Born {_date_text(born)}."], "table": None,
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
    return f"{abs(diff):.2f} {'less' if diff > 0 else 'more'}"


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

    made = f"{sm['fgm']} of {sm['fga']}"
    answer = f"{name} {'scores' if season == CURRENT_SEASON else 'scored'} {sm['pps']:.2f} points per {label} {_when(season)}."
    analysis = [f"He's made {made}." if season == CURRENT_SEASON else f"He made {made}.",
                f"A league-average shooter would score {sm['xpps']:.2f} from the same spots, "
                f"{_per_shot_phrase(round(sm['pps'], 2) - round(sm['xpps'], 2))}."]
    best_spot = None
    if filtered:
        analysis.append(f"On all his shots he scores {overall['pps']:.2f}.")
    else:
        zones = S.by_zone(shots, min_fga=15)
        if not zones.empty:
            best = zones.sort_values("vs_league", ascending=False).iloc[0]
            best_spot = f"Best spot: {_spot(best)}, at {best['pps']:.2f} points per shot."
            analysis.append(best_spot)
    if sm["fga"] < 20:
        analysis.append(f"Small sample: {sm['fga']} shot{'' if sm['fga'] == 1 else 's'}.")

    # tough-shot context from the season tracking splits
    if not split_df.empty and (late or (action and action in ("Turnaround", "Fadeaway",
                                                               "Step Back", "Pullup"))):
        def pct(split, rng):
            row = split_df[(split_df["split"] == split) & split_df["range"].str.startswith(rng)]
            return None if row.empty else row.iloc[0]
        tight, very_late = pct("defender", "0-2"), pct("shot_clock", "4-0")
        bits = []
        if very_late is not None:
            bits.append(f"{very_late['fg_pct']:.1%} in the last 4 seconds of the shot clock")
        if tight is not None:
            bits.append(f"{tight['fg_pct']:.1%} with a defender within 2 feet")
        if bits:
            analysis.append(f"He {'shoots' if season == CURRENT_SEASON else 'shot'} {' and '.join(bits)}.")

    table = S.by_zone(subset)
    hexes = S.court_hexes(subset)
    chart = None
    if sum(h["fga"] for h in hexes) >= 5:
        chart = {"type": "court", "hexes": hexes, "radius": S.HEX_RADIUS,
                 "title": f"{name}, {label}s, {plain_season(season).lower()}"}
    return {"answer": answer, "analysis": analysis, "table": table,
            "data": {"season": season, "chart": chart, "best_spot": best_spot,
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
    note = (f"Only {n_seasons} seasons are loaded; run seed.py --history for the rest."
            if partial else "")

    if params.get("most"):
        scope = hits[hits["season"] == params["season"]] if params.get("season") else hits
        where = _when(params["season"]) if params.get("season") else f"since {first}"
        for key, keep, word in (("since", lambda d, day: d >= day, "since"), ("until", lambda d, day: d < day, "before")):
            day = params.get(key)
            if day:
                if not re.match(r"\d{4}-\d\d-\d\d", str(day)):        # "since the trade"
                    raise QueryError("That needs a date: try a year, like since 2010.")
                scope = scope[keep(scope["game_date"].astype(str).str[:10], str(day)[:10])]
                where = f"{word} {str(day)[:4] if str(day)[5:10] == '01-01' else pd.Timestamp(day).strftime('%b %-d, %Y')}"
        nobody = ""
        if scope.empty and params.get("season") == CURRENT_SEASON and len(hits):
            nobody, scope, where = f"Nobody has one {_when(CURRENT_SEASON)}.", hits, f"since {first}"      # too rare to ask about one season
        if scope.empty:
            raise QueryError(f"Nobody has a game with {text} {where}.")
        top = (scope.groupby("player_name").size().sort_values(ascending=False)
               .rename("games").reset_index())
        leader = top.iloc[0]
        answer = f"{leader['player_name']} has the most games with {text} {where}: {leader['games']}."
        return {"answer": answer,
                "analysis": [*([nobody] if nobody else []), f"There have been {len(scope):,} in all." if len(top) > 1 else "Nobody else has one.", note],
                "table": top.head(25), "data": {"games": len(scope), "leader": leader["player_name"]}}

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
        this = f"{text} has happened {len(now)} times this season, most often by {who.index[0]}"
    answer = this + "."
    analysis = []
    if params.get("player"):
        mine = hits[hits["player_name"] == params["player"]]
        analysis.append(f"{params['player']} has {len(mine)} such game{'s' if len(mine) != 1 else ''}"
                        " in his career.")
    if not before.empty:
        top = before["player_name"].value_counts()
        last = before.iloc[-1]
        n = len(before)
        analysis.append(f"It happened {n:,} time{'' if n == 1 else 's'} before this season, back to {first}"
                        + (f", {top.iloc[0]} of them by {top.index[0]}." if top.iloc[0] >= 3 else "."))
        analysis.append(f"The last was {last['player_name']} on {_date_text(last['game_date'])}.")
    else:
        analysis.append(f"It never happened before this season, back to {first}.")

    # what matched the same night in other decades is the chart's and the table's job
    decades = H.decade_table(games, seasons, line, CURRENT_SEASON)
    since = seasons[seasons["season"] >= first]
    if any(since[f"coverage_{s}"].min() < 0.9 for s in line):
        analysis.append("Older seasons are missing some box scores, so early counts are low.")
    analysis.append(note)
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
    return {"answer": answer, "analysis": analysis, "table": decades,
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
    df["game_date"] = _dates(df["game_date"]).dt.strftime("%Y-%m-%d")
    top = df.iloc[0]
    tied = int((df[stat] == top[stat]).sum())

    value = int(top[stat]) if float(top[stat]).is_integer() else top[stat]
    word = "most" if not params.get("ascending") else "lowest" if stat == "plus_minus" else "fewest"
    answer = (f"{player['full_name']}'s {word} {STAT_WORDS.get(stat, STAT_LABELS.get(stat, stat))} in a game"
              f"{_describe_filters(params)} is {value}, "
              + ("" if params.get("opponent") else f"vs the {_nick(top['matchup'][-3:])} ")
              + f"on {_date_text(top['game_date'])}.")
    analysis = [f"Based on {len(df):,} game{'' if len(df) == 1 else 's'} since {first_season}."]
    if tied > 1:
        analysis.insert(0, f"He has done it {tied} times." if tied > 2 else "He has done it twice.")
    return {"answer": answer, "analysis": analysis, "table": df.head(limit).reset_index(drop=True),
            "data": {"value": float(top[stat]), "game_date": top["game_date"]}}


def _player_games(params):
    """All of a player's games matching the filters, oldest first, with a
    readable season and date. Returns (player, DataFrame)."""
    player, where, args = _game_filters(params)
    cols = COUNTING_STATS + GAME_ONLY_STATS
    with _connect() as conn:
        df = pd.read_sql(
            f"SELECT game_id, game_date, season_id, matchup, wl, {', '.join(cols)} "
            f"FROM games WHERE {where}", conn, params=args)
    if df.empty:
        raise QueryError(f"No {player['full_name']} games{_describe_filters(params)} "
                         "in the database.")
    df = _apply_situation(df, player, params)
    df = _apply_age(df, player, params)
    df = _apply_dates(df, params)
    if df.empty:
        raise QueryError(f"No {player['full_name']} games{_describe_filters(params)}.")
    df["game_date"] = _dates(df["game_date"])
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
    if conditions == {"pts": 10, "reb": 10, "ast": 10}:
        return "a triple-double"
    conditions, dd = _split_double(conditions)
    words = {"fg3m": "threes", "fg3a": "3-point attempts", "min": "minutes", "plus_minus": "plus-minus"}
    parts = [f"{v}+ {words.get(k) or STAT_WORDS.get(k, k)}" for k, v in conditions.items()]
    return _and((["a double-double"] if dd else []) + parts)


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

    ranked = table.sort_values(stats[0], ascending=(stats[0] == "tov"))
    last = [n.split()[-1] for n in ranked["player"]]
    if len(set(last)) < len(last):
        last = list(ranked["player"])
    scope = _describe_filters(params).strip() or "career"
    lines = [_stat_line({s: r[s] for s in stats}) for _, r in ranked.iterrows()]
    answer = (f"{last[0]} {_averaged(params.get('season'))} {lines[0]}; "
              + "; ".join(f"{n} {line}" for n, line in zip(last[1:], lines[1:]))
              + (f", {scope}." if scope != "career" else "."))
    analysis = ["Career numbers, regular season."] if scope == "career" else ["Regular season only."]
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
    return {"answer": answer, "analysis": analysis, "table": table,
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


def _honor_tally(df, kind):
    """'3 titles', 'no MVPs'."""
    n = int((df["kind"] == kind).sum())
    return _honor_count(n, kind) if n else f"no {HONOR_WORDS[kind][1]}"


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
        lead = []
        if any(k in known for k in focus):
            lead = [f"{scope[0].upper()}{scope[1:]}, " + "; ".join(
                f"{name} {'has' if ongoing else 'had'} {_and(_honor_tally(h, k) for k in focus if k in known)}"
                for (name, h, _), ongoing in zip(slices, active)) + "."]
        # honors are a career's tally, so only for "through" / "by" an age
        chart = None if exact else _honors_chart(slices, known, focus, scope)
        return lead, chart

    rows, bits, notes, unplayed, slices, active = [], [], [], [], [], []
    for p in players:
        inside = (p["dates"] >= p["start"]) & (p["dates"] < p["cutoff"])
        df = p["df"][inside.values]
        h = p["honors"][(p["honors"]["date"] >= p["start"]) & (p["honors"]["date"] < p["cutoff"])]
        slices.append((p["player"]["full_name"], h, p["player"]["id"]))
        r = summarize(p, df, scope, h)
        rows.append(r)
        short = p["cutoff"] > today and p["player"].get("is_active") is not False
        active.append(short)
        avg = _stat_line({s: r[s] for s in stats}) if len(df) else ""
        now = int((today - p["born"]).days // 365.25)
        if exact and df.empty:
            bits.append(f"{r['player']} " + (f"hasn't turned {age} yet" if now < age else f"didn't play at {age}"))
            continue
        if df.empty:
            unplayed.append(p)
            continue
        bits.append(f"{r['player']} {'is averaging' if short else 'averaged'} {avg}")
        if exact:
            seasons = sorted(set(df["season"]))
            notes.append(f"{r['player']}: {r['gp']} games, {' and '.join(dict.fromkeys((seasons[0], seasons[-1])))}"
                         f"{', so far' if short else ''}.")
        else:
            points = f" and {r['total_pts']:,} points" if "total_pts" in r else ""
            notes.append(f"{r['player']}: {r['gp']:,} games{points}"
                         + (f" so far, at {now}" if short and age > now else "") + ".")
    for p in unplayed:
        debut = int((p["dates"].min() - p["born"]).days // 365.25)
        bits.append(f"{p['player']['full_name']} hadn't played in the NBA yet")
        notes.append(f"{p['player']['full_name']} debuted at {debut}.")

    lead, chart = honors_lines(slices, scope)
    averages = "; ".join(bits) + "."
    answer, analysis = ((lead[0], [averages] + notes) if lead else
                        (f"{scope[0].upper()}{scope[1:]}, {averages}", notes))

    if unplayed and params.get("age") is None:
        # compare by season number instead: the newer player's latest season
        n = min(p["df"]["season"].nunique() for p in players)
        nth, through, season_rows, season_slices = [], [], [], []
        for p in players:
            order = list(dict.fromkeys(p["df"]["season"]))
            season = order[n - 1]
            none = p["honors"].iloc[0:0]
            r = summarize(p, p["df"][p["df"]["season"] == season], f"season {n}, {season}", none)
            season_rows.append(r)
            avg = _stat_line({s: r[s] for s in stats})
            nth.append(f"{r['player']} {_averaged(season)} {avg}")
            h = p["honors"][p["honors"]["season"].isin(order[:n])]
            season_slices.append((p["player"]["full_name"], h, p["player"]["id"]))
            through.append(summarize(p, p["df"][p["df"]["season"].isin(order[:n])],
                                     f"first {n} seasons", h))
        rows = season_rows + through + rows
        active = [False] * len(season_slices)
        lead, chart = honors_lines(season_slices, f"in their first {n} seasons")
        late = " and ".join(p["player"]["full_name"] for p in unplayed)
        averages = f"In their {_ordinal(n)} seasons, " + "; ".join(nth) + "."
        answer, analysis = (lead[0], [averages]) if lead else (averages, [])
        analysis.append(f"Compared by season because {late} hadn't played in the NBA {scope}.")
        if "total_pts" in through[0]:
            analysis.append(f"Through {n} season{'' if n == 1 else 's'}: " + "; ".join(
                f"{r['player']} {r['total_pts']:,} points in {r['gp']:,} games"
                for r in through) + ".")
    table = pd.DataFrame(rows)
    shown = table.drop(columns=[k for k in HONORS if k in table.columns])  # the trophy chart has them
    return {"answer": answer, "analysis": analysis, "table": shown,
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
    answer = f"{player['full_name']}'s teams are {wins:,}-{losses:,}{when}{_describe_filters(params)}."
    analysis = [f"That's a {_rate(pct)} winning percentage."]
    if params.get("season") and not conditions and not params.get("opponent") and not params.get("home_away"):
        without = _record_without(player, df, params["season"])
        if without:
            answer, analysis, by_season = without["answer"], without["analysis"], without["table"]
    return {"answer": answer, "analysis": analysis, "table": by_season,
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
    last = player["full_name"].split()[-1]
    when = _when_text(conditions)
    scope = f" {_when(params['season'])}" if params.get("season") else ""
    analysis = []
    answer = f"The {name} are {w1}-{l1} when {player['full_name']} {when}{scope}"
    if len(no):
        answer += f" and {w2}-{l2} when he doesn't."
        if p1 == p1 and p2 == p2:
            gap = p1 - p2
            analysis.append("It barely changes how often they win." if abs(gap) < 0.03 else
                            f"They win {abs(gap) * 100:.0f} percentage points {'more' if gap > 0 else 'less'} "
                            "often when he does.")
    else:
        answer += "."
        analysis.append("He has done it in every game he's played for them.")
    if len(yes) < 10:
        analysis.append(f"Small sample: {len(yes)} such game{'s' if len(yes) != 1 else ''}.")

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
    return {"answer": answer, "analysis": analysis, "table": pd.DataFrame(rows),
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
    live = season == CURRENT_SEASON
    answer = (f"{first} {'is shooting' if live else 'shot'} {pct(now['fg_pct'])} from the field and "
              f"{pct(now['fg3_pct'])} from three {_when(season)}.")
    analysis = [f"True shooting: {pct(now['ts_pct'])}"
                + (f", {'above' if now['ts_pct'] > lg else 'below'} the league's {lg:.1%}" if lg else "")
                + (f", {'up' if now['ts_pct'] > then['ts_pct'] else 'down'} from {pct(then['ts_pct'])} the season before"
                   if then and then.get("ts_pct") and abs(now["ts_pct"] - then["ts_pct"]) >= 0.01 else "") + ".",
                f"He {'takes' if live else 'took'} {now['fg3a']:.1f} threes a game and {'makes' if live else 'made'} "
                f"{pct(now['ft_pct'])} at the line."]
    chart = None
    try:
        sv = (shot_value({"player": first, "season": season}).get("data") or {})
        chart = sv.get("chart")
        analysis.append(sv.get("best_spot"))
    except Exception:
        pass
        pass
    table = pd.DataFrame([{"season": s_, "gp": r["gp"], "fga": r["fga"], "fg_pct": r["fg_pct"], "fg3a": r["fg3a"],
                           "fg3_pct": r["fg3_pct"], "fta": r["fta"], "ft_pct": r["ft_pct"], "ts_pct": r["ts_pct"]}
                          for s_, r in ((season, now), (prev, then)) if r])
    data = {"chart": chart} if chart else {}
    return {"answer": answer, "analysis": analysis, "table": table, "data": data}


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
    rank = None
    if season == CURRENT_SEASON:
        with _connect() as conn:
            lg = pd.read_sql("SELECT player_id, gp, ast FROM league_stats WHERE gp > 0", conn)
        q = lg[lg["gp"] >= 0.5 * lg["gp"].max()].assign(apg=lambda d: d["ast"] / d["gp"])
        rank = int((q["apg"] > apg).sum()) + 1
    first = player["full_name"]
    answer = f"{first} {_averaged(season)} {apg:.1f} assists and {tpg:.1f} turnovers a game {_when(season)}."
    analysis = [f"That's {ratio:.1f} assists per turnover"
                + (f", and {_ordinal(rank)} in the league in assists" if rank and rank <= 30 else "") + "."]
    if len(prev) >= 20:
        papg, pr = prev["ast"].mean(), prev["ast"].sum() / max(1, prev["tov"].sum())
        analysis.append(f"The season before: {papg:.1f} assists a game, {pr:.1f} per turnover.")
    best = g.sort_values("ast", ascending=False).iloc[0]
    analysis.append(f"Season high: {int(best['ast'])} assists, vs {best['matchup'][-3:]} on {_date_text(best['game_date'])}.")
    table = g.sort_values("game_date", ascending=False)[["game_date", "matchup", "wl", "ast", "tov", "pts", "min"]].head(15)
    return {"answer": answer, "analysis": analysis, "table": table, "data": {}}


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
    g["date"] = _dates(g["game_date"])
    tg["date"] = _dates(tg["game_date"])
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
        return "; ".join(f"{r.player}, {r.out_now} straight" for r in o.itertuples())

    def worst(t, n=3):
        o = df[df["team"] == t].sort_values("lost", ascending=False).head(n)
        return "; ".join(f"{r.player}, {r.missed} of {r.games}" for r in o.itertuples())

    if params.get("team"):
        t = params["team"].upper()
        if t not in per.index:
            return {"answer": f"The {nick(t)} haven't lost any regular scorers to absences this season.",
                    "table": pd.DataFrame(), "data": {}}
        rank = int(list(per.index).index(t)) + 1
        mine = df[df["team"] == t].sort_values("lost", ascending=False)
        out = out_list(t)
        answer = (f"The {nick(t)} are missing {per[t]:.1f} points a game to absences this season, "
                  + ("the most" if rank == 1 else f"{_ordinal(rank)} most") + " in the league.")
        analysis = [f"Out now: {out}." if out else "Nobody is out right now.",
                    f"Games missed: {worst(t, 5)}.",
                    "That counts the usual scoring of players averaging 10+ points, out for any reason."]
        table = mine[["player", "ppg", "missed", "games", "out_now"]].round(1)
        return {"answer": answer, "analysis": analysis, "table": table, "data": {}}
    top = per.head(int(params.get("limit", 8)))
    first_t = top.index[0]
    answer = f"The {nick(first_t)} have lost the most to absences this season: {top.iloc[0]:.1f} points a game."
    analysis = [f"Out now: {out_list(first_t)}." if out_list(first_t) else "",
                "That counts the usual scoring of players averaging 10+ points, out for any reason."]
    table = pd.DataFrame([{"team": nick(t), "pts_missing": round(float(v), 1), "out_now": out_list(t) or "–",
                           "most_missed": worst(t, 2)} for t, v in top.items()])
    chart = {"type": "bars", "unit": "points a game missing", "highlight": 0,
             "items": [{"label": nick(t), "tick": nick(t), "value": round(float(v), 1)} for t, v in top.items()]}
    return {"answer": answer, "analysis": analysis, "table": table, "data": {"chart": chart}}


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
    l10 = f"{f['last10'][0]}-{f['last10'][1]}"
    if cur["length"] >= 2:
        answer = (f"The {nick} have {'won' if won else 'lost'} {cur['length']} straight and are {l10} over their last 10.")
    else:
        answer = f"The {nick} {'won' if won else 'lost'} their last game and are {l10} over their last 10."
    outscore = lambda m: f"outscoring opponents by {m:.1f} a game" if m >= 0 else f"being outscored by {-m:.1f} a game"
    analysis = [f"They're {outscore(m10)} in that stretch, against {f['margin']:+.1f} for the season."]
    record = f"{f['w']}-{f['l']}"
    for key, word in (("longest_w", "winning"), ("longest_l", "losing")):
        r = f[key]
        if not r or r["length"] < 2:
            continue
        a, b = r["span"]
        line = f"Longest {word} streak: {r['length']}, {fmt(a)} to {fmt(b)}"
        if r["chance"] < 0.25:
            line += f"; a team this good has one that long in only {pct(r['chance'])} of seasons"
        analysis.append(line + ".")
    table = pd.DataFrame([{"split": "Last 10", "record": f"{f['last10'][0]}-{f['last10'][1]}", "margin": round(m10, 1)},
                          {"split": "Season", "record": record, "margin": round(f["margin"], 1)}])
    chart = {"type": "streak", "team": nick, "results": f["results"]}
    return {"answer": answer, "analysis": analysis, "table": table, "data": {"chart": chart}}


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
            answer = (f"{top['player']} has the biggest scoring jump this season: {top['then']['pts']:.1f} to "
                      f"{top['now']['pts']:.1f} points a game.")
            analysis = [f"It's mostly from {B.main_reason(top['split'])}."]
            table = pd.DataFrame([{"player": r["player"], "last_season": round(r["then"]["pts"], 1),
                                   "this_season": round(r["now"]["pts"], 1), "jump": round(r["jump"], 1),
                                   "mostly": B.main_reason(r["split"])} for r in rows])
            return {"answer": answer, "analysis": analysis, "table": table, "data": {}}
        player = _resolve_player(params["player"])
        b = B.player(conn, player["id"], season)
    if not b:
        raise QueryError(f"Not enough {player['full_name']} games to compare.")
    now, then, sp, lbl = b["now"], b["then"], b["split"], b["then_label"]
    before = lbl if lbl == "last season" else "over " + lbl
    first = player["full_name"]
    diff = now["pts"] - then["pts"]
    analysis = []
    if abs(diff) < 2:
        answer = f"No: {first} is scoring {now['pts']:.1f} points a game, about the same as {before}."
        analysis.append(f"He averaged {then['pts']:.1f} {before}.")
    else:
        answer = (f"{first} is scoring {now['pts']:.1f} points a game, {'up' if diff > 0 else 'down'} from "
                  f"{then['pts']:.1f} {before}.")
        was = lambda k, d=1: f"{'up' if now[k] > then[k] else 'down'} from {then[k]:.{d}f}"
        why = {"volume": f"he takes {now['fga']:.1f} shots a game, {was('fga')}",
               "minutes": f"he plays {now['min']:.1f} minutes a game, {was('min')}",
               "efficiency": f"his true shooting is {pct(now['ts'])}, "
                             f"{'up' if now['ts'] > then['ts'] else 'down'} from {pct(then['ts'])}"}
        order = sorted(sp, key=lambda k: -sp[k])
        analysis.append(f"Mostly {B.main_reason(sp) if diff > 0 else {'volume': 'fewer shots', 'minutes': 'fewer minutes', 'efficiency': 'worse shooting'}[order[0]]}: {why[order[0]]}.")
        analysis += [f"{'Also' if sp[k] > 0 else 'Working the other way'}, {why[k]}."
                     for k in order[1:] if abs(sp[k]) >= 0.15]
    l10 = b["last10"]
    if l10 and l10["gp"] >= 10 and abs(l10["pts"] - now["pts"]) >= 2:
        analysis.append(f"Over his last 10 games he's at {l10['pts']:.1f}.")
    table = pd.DataFrame([{"split": "This season", "gp": now["gp"], "pts": round(now["pts"], 1), "min": round(now["min"], 1),
                           "fga": round(now["fga"], 1), "fg3a": round(now["fg3a"], 1), "fta": round(now["fta"], 1),
                           "ts_pct": round(now["ts"], 3)},
                          {"split": lbl.capitalize(), "gp": then["gp"], "pts": round(then["pts"], 1), "min": round(then["min"], 1),
                           "fga": round(then["fga"], 1), "fg3a": round(then["fg3a"], 1), "fta": round(then["fta"], 1),
                           "ts_pct": round(then["ts"], 3)}])
    return {"answer": answer, "analysis": analysis, "table": table, "data": {"jump": diff, "split": sp}}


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

    params: player, now (start with where he stands on the injury report).
    """
    from engine import champions, injuries
    player, df = _player_games(params)
    df = df.assign(date=pd.to_datetime(df["game_date"]), team=df["matchup"].str[:3])
    with _connect() as conn:
        try:
            played_in, played_for = list(df["season"].unique()), list(df["team"].unique())
            tg = pd.read_sql("SELECT season, team, game_date FROM team_games WHERE season IN (%s) AND team IN (%s)"
                             % (",".join("?" * len(played_in)), ",".join("?" * len(played_for))), conn,
                             params=played_in + played_for)
        except Exception as e:
            raise QueryError("Games missed needs every team's schedule. "
                             "Run: venv/bin/python seed.py --teams") from e
        names = champions.team_names(conn)
        today = injuries.standing(conn, player["full_name"], pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d"))
    tg["date"] = _dates(tg["game_date"])
    rows, current_out = [], None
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
        dates = sorted(_dates(sched["game_date"]))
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
    first = player["full_name"]
    nick = lambda t, ssn: champions.team_name(names, t, ssn).split()[-1]
    fmt = lambda d: f"{d.strftime('%b')} {d.day}"
    # the headline is the question asked: games played and missed this season
    # (over his career, for someone who hasn't played this season)
    answer, analysis = None, []
    cur = table[table["season"] == CURRENT_SEASON]
    if len(cur):
        r = cur.iloc[0]
        team = _possessive(nick(r["_team"], CURRENT_SEASON))
        if r["missed"]:
            answer = (f"{first} has played {r['gp']} of the {team} {r['team_games']} games this season "
                      f"and missed {r['missed']}.")
            if current_out and current_out[0] >= 2:
                n, since, _ = current_out
                analysis.append(f"He hasn't played since {fmt(since)}, {n} games ago.")
            elif r["longest_out"] >= 3 and r["_span"]:
                analysis.append(f"That includes {r['longest_out']} straight from {fmt(r['_span'][0])} to {fmt(r['_span'][1])}.")
        else:
            answer = f"{first} has played all {r['team_games']} of the {team} games this season."
    if today and params.get("now"):
        if answer:
            analysis.insert(0, answer.replace(first, "He", 1))
        answer = f"{first} {today}."
    elif today:
        analysis.insert(0, f"He {today}.")
    elif today == "" and params.get("now") and len(cur):
        analysis.insert(0, "He isn't on the injury report.")
    past = table[table["season"] != CURRENT_SEASON]
    if "retired" in past:
        past = past[~past["retired"].fillna(False).astype(bool)]
    if len(past) and int(past["team_games"].sum()):
        total, sched = int(past["missed"].sum()), int(past["team_games"].sum())
        line = f"missed {total:,} of his teams' {sched:,} games"
        if answer:
            analysis.append(f"{'Before this season he' if len(cur) else 'He'} {line}, {total / sched:.0%}.")
        else:
            answer = f"{first} {line}."
            analysis.append(f"That's {total / sched:.0%}.")
        whole = past[(past["gp"] == 0) & (past["team_games"] >= 30)]     # a real season, not a few games before a retirement
        worst = past.loc[past["missed"].idxmax()]
        if len(whole):
            analysis.append(f"He missed all of {_and(whole['season'])}.")
        elif worst["missed"] >= 5:
            analysis.append(f"The most was {worst['missed']} in {worst['season']}.")
    if not answer:
        raise QueryError(f"No team schedule stored for {first}'s seasons.")
    if windows:
        analysis.append("Games during his "
                        + _and(f"{label}, {pd.Timestamp(a).strftime('%b %Y')} to {pd.Timestamp(b).strftime('%b %Y')}"
                               if not label.startswith("retired") else
                               f"retirement, {pd.Timestamp(a).strftime('%b %Y')} to {pd.Timestamp(b).strftime('%b %Y')}"
                               for a, b, label in windows) + ", don't count as missed.")
    analysis.append("Missed for any reason: injury, rest or suspension.")
    show = table.drop(columns=["_span", "_team", "_strip"] + (["retired"] if "retired" in table else []),
                      errors="ignore").sort_values("season", ascending=False)
    chart = {"type": "availability", "player": first,
             "seasons": [{"season": r["season"], "team": r["team"], "gp": int(r["gp"]), "missed": int(r["missed"]),
                          "retired": bool(r.get("retired")), "games": [gm[:2] for gm in r["_strip"]]}
                         for r in sorted(rows, key=lambda r: r["season"], reverse=True)]}
    return {"answer": answer, "analysis": analysis, "table": show,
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
    rank_txt = lambda r: f", {_ordinal(r)} in the league" if r and r <= 25 else ""
    tov_rank = None
    if not lg.empty:
        q = lg[lg["gp"] >= 0.5 * lg["gp"].max()].copy()
        q["tpg"] = q["tov"] / q["gp"]
        tov_rank = int((q["tpg"] > tov_pg).sum()) + 1
    first = player["full_name"]
    live = season == CURRENT_SEASON
    turnovers = f"{tov_pg:.1f} times a game{rank_txt(tov_rank)}"
    if usg is not None:
        answer = f"{first} {'uses' if live else 'used'} {usg:.1f}% of his team's plays {_when(season)}{rank_txt(usg_rank)}."
        analysis = [f"He {'turns' if live else 'turned'} it over {turnovers}."]
    else:
        answer = f"{first} {'turns' if live else 'turned'} it over {turnovers} {_when(season)}."
        analysis = []
    analysis += [f"That's on {rate:.1%} of the plays he finishes; his career marks are {career_tov:.1f} and {career_rate:.1%}."]
    if usg is not None:
        analysis.append("Usage is Basketball-Reference's: plays he ends while on the floor.")
    table = pd.DataFrame([{"measure": "Usage rate", "value": None if usg is None else round(usg, 1), "rank": usg_rank},
                          {"measure": "Turnovers a game", "value": round(float(tov_pg), 1), "rank": tov_rank},
                          {"measure": "Turnover rate", "value": round(float(rate) * 100, 1), "rank": None},
                          {"measure": "Minutes a game", "value": round(float(mpg), 1), "rank": None}])
    return {"answer": answer, "analysis": analysis, "table": table, "data": {"usg": usg, "tov_rate": rate}}


def without(params):
    """His team's record in the games he missed (and with him, for comparison).

    params: player, optional team and season (default: this season).
    """
    season = params.get("season") or CURRENT_SEASON
    player, df = _player_games({"player": params["player"], "season": season})
    if params.get("team"):
        team = params["team"].upper()
        df = df[df["matchup"].str[:3] == team]
        if df.empty:
            raise QueryError(f"{player['full_name']} hasn't played for that team {_when(season)}.")
    out = _record_without(player, df, season, lead="without")
    if not out:
        raise QueryError("Team results aren't loaded (run seed.py --teams).")
    return {**out, "data": {}}


def power_rankings(params):
    """Our playoff-minded team ranking (engine/power.py). params: optional team."""
    from engine import projections as P
    with _connect() as conn:
        o = P.this_season(conn, "power")
        nick = _nicks(conn)
    if not o:
        raise QueryError("It's too early in the season for power rankings, or playoff history isn't loaded.")
    name = lambda r: nick(r["team"], CURRENT_SEASON)
    flags = lambda r: "; ".join(f"{x['player']}: {x['why']}" for x in r["risk"])
    table = pd.DataFrame([{"rank": r["rank"], "team": name(r), "strength": r["strength"], "record": r["record"]} for r in o["teams"][:15]])
    c = o["champions"]
    how = f"At this point in {c['seasons']} past seasons, the eventual champion was in its top three {c['ours']} times, against {c['record']} for the standings."
    if params.get("team"):
        r = next((x for x in o["teams"] if x["team"] == params["team"].upper()), None)
        if not r:
            raise QueryError("That team isn't in this season's games.")
        cold = r["threes"]
        table = pd.DataFrame([{"category": m["name"], "league_rank": m["rank"]} for m in r["metrics"]])
        return {"answer": f"The {name(r)} are {_ordinal(r['rank'])} in our playoff power rankings with a strength of {r['strength']:.1f}, and {_ordinal(r['record_rank'])} by record.",
                "analysis": [*([r["reason"]] if r.get("reason") else []), f"They're {' and '.join(r['why'])}.", *([f"Out for the season: {', '.join(r['gone'])}."] if r.get("gone") else []),
                             *([f"Injury watch: {flags(r)}."] if r["risk"] else []),
                             f"They take the {_ordinal(cold['rank'])}-most threes for their shots, and are {cold['w']}-{cold['l']} on cold three-point nights.", how],
                "table": table, "data": {"method": o["method"]}}
    a, b, d = o["teams"][:3]
    return {"answer": f"The {name(a)} lead our playoff power rankings, ahead of the {name(b)} and the {name(d)}.",
            "analysis": [f"The {name(a)} have a strength of {a['strength']:.1f}; an average team is 50.", how], "table": table, "data": {"method": o["method"]}}


def season_wins(params):
    """How many games a team will win (engine/season_wins.py). params: team, mark."""
    from engine import projections as P
    with _connect() as conn:
        o = P.this_season(conn, "wins")
        nick = _nicks(conn)
    if not o:
        raise QueryError("It's too early in the season to project wins, or the schedule isn't loaded.")
    mark, marks = params.get("mark"), o["marks"]
    near = min(marks, key=lambda m: (abs(m - mark), m)) if mark else None
    table = pd.DataFrame([{"team": nick(t["team"], CURRENT_SEASON), "w": t["w"], "l": t["l"], "projected_wins": t["wins"],
                           "range": f"{t['low']}-{t['high']}", **{f"{m} wins": t["marks"][str(m)] for m in marks}} for t in o["teams"][:12]])
    how = [f"Replayed from this point in {o['check']['seasons']} past seasons, the win totals were off by {o['check']['off']:.0f} on average."]
    if not params.get("team"):
        t = o["teams"][0]
        return {"answer": f"The {nick(t['team'], CURRENT_SEASON)} project to win the most: about {t['wins']}, most likely {t['low']} to {t['high']}.",
                "analysis": how, "table": table, "data": {"method": o["method"]}}
    t = next((x for x in o["teams"] if x["team"] == params["team"].upper()), None)
    if t is None:
        raise QueryError("That team isn't in this season's games.")
    name = nick(t["team"], CURRENT_SEASON)
    pace = f"The {name} are {t['w']}-{t['l']} and project to about {t['wins']} wins, most likely {t['low']} to {t['high']}."
    if mark:
        say = {"Could go either way": "could go either way"}.get(t["marks"][str(near)], t["marks"][str(near)].lower())
        about = f"{near} wins" if near == mark else f"The closest mark we track is {near}, and it"
        answer = f"{about} for the {name}: {say}." if near == mark else f"{about}'s {say} for the {name}."
        return {"answer": answer, "analysis": [pace, *how], "table": pd.DataFrame([
            {"wins": m, "how_likely": t["marks"][str(m)]} for m in marks]), "data": {"method": o["method"]}}
    return {"answer": pace, "analysis": how, "table": pd.DataFrame([{"wins": m, "how_likely": t["marks"][str(m)]} for m in marks]),
            "data": {"method": o["method"]}}


def clutch(params):
    """Clutch scoring this season (engine/clutch.py). params: optional player."""
    from engine import clutch as C
    with _connect() as conn:
        d = C.season(conn, CURRENT_SEASON)
        names = dict(conn.execute("SELECT player_id, player_name FROM games WHERE season_id = ? GROUP BY player_id",
                                  (f"2{CURRENT_SEASON[:4]}",))) if len(d) else {}
    if d.empty:
        raise QueryError("Clutch scoring isn't loaded yet.")
    d["player"] = d["player_id"].map(names)
    table = pd.DataFrame({"rank": d["rank"], "player": d["player"], "pts": d["pts"], "games": d["games"], "fgm": d["fgm"], "fga": d["fga"],
                          "ftm": d["ftm"], "fta": d["fta"], "ts_pct": d["ts"].round(3)})
    what = "Clutch is the last five minutes of the fourth quarter or overtime with the score within five points."
    if params.get("player"):
        player = _resolve_player(params["player"])
        mine = d[d["player_id"] == player["id"]]
        if mine.empty:
            raise QueryError(f"{player['full_name']} hasn't taken a clutch shot this season.")
        r = mine.iloc[0]
        return {"answer": f"{player['full_name']} has {int(r['pts'])} clutch points this season, {_ordinal(int(r['rank']))} in the league.",
                "analysis": [f"He's {int(r['fgm'])} of {int(r['fga'])} from the field and {int(r['ftm'])} of {int(r['fta'])} at the line, "
                             f"in {int(r['games'])} games.", what], "table": table[table["player"] == r["player"]], "data": {}}
    a, b = d.iloc[0], d.iloc[1]
    return {"answer": f"{a['player']} has the most clutch points this season: {int(a['pts'])}, ahead of {b['player']} with {int(b['pts'])}.",
            "analysis": [what], "table": table.head(10), "data": {}}


def award_race(params):
    """Our MVP or Defensive Player of the Year ranking (engine/award_race.py).
    params: award, optional player (where he ranks)."""
    from engine import projections as P
    with _connect() as conn:
        o = P.this_season(conn, "awards")
    if not o:
        raise QueryError("It's too early in the season for award rankings, or the award history isn't loaded.")
    r = next(x for x in o["races"] if x["id"] == params.get("award", "mvp"))
    ps = r["players"]
    move = lambda p: "new" if not p["was"] or p["was"] > 30 else "–" if p["was"] == p["rank"] else f"{'up' if p['was'] > p['rank'] else 'down'} {abs(p['was'] - p['rank'])}"
    table = pd.DataFrame([{"rank": p["rank"], "player": p["player"], "team": p["team"], "points": p["points"], "week": move(p)} for p in ps])
    has = lambda p: f" with {p['points']:.1f} points" if p.get("points") is not None else ""
    if params.get("player"):
        name = _resolve_player(params["player"])["full_name"]
        p = next((x for x in ps if x["player"] == name), None)
        answer = f"{name} is No. {p['rank']} in our {r['name']} ranking{has(p)}." if p else f"{name} isn't in the top {len(ps)} of our {r['name']} ranking."
        analysis = [f"His case: {', '.join(p['why'])}.", *(f"{t}." for t in p.get("story", []))] if p else []
    else:
        answer = f"{ps[0]['player']} leads our {r['name']} ranking{has(ps[0])}, ahead of {ps[1]['player']} and {ps[2]['player']}."
        analysis = []           # ask about a player for his case
    return {"answer": answer, "analysis": analysis + ["100 points is the average past winner at this point of the season.", r["check"]], "table": table, "data": {"method": o["method"]}}


def former_teams(params):
    """A player's record and scoring against teams he used to play for: every
    regular-season game against a franchise he had already left. A team he went
    back to doesn't count while he was there again.

    params: player, optional season, team (only that former team).
    """
    player, df = _player_games({"player": params["player"]})
    name = player["full_name"]
    with _connect() as conn:
        try:        # a franchise keeps its id when it moves or is renamed
            ids = {(t, s): i for t, s, i in conn.execute("SELECT DISTINCT team, season, team_id FROM team_games")}
        except Exception:
            ids = {}
        nick = _nicks(conn)
    own, other = df["matchup"].str[:3], df["matchup"].str[-3:]
    key = lambda t, s: ids.get((t, s), t)
    df = df.assign(mine=[key(t, s) for t, s in zip(own, df["season"])], opp=[key(t, s) for t, s in zip(other, df["season"])],
                   abbr=other)
    been, former = [], []
    for mine, opp in zip(df["mine"], df["opp"]):        # oldest first
        if mine not in been:
            been.append(mine)
        former.append(opp in been and opp != mine)
    if len(been) < 2:
        raise QueryError(f"{name} has only played for one team.")
    faced = df[former]
    if params.get("season"):
        faced = faced[faced["season"] == params["season"]]
    if params.get("team"):
        faced = faced[faced["abbr"] == params["team"].upper()]
    if faced.empty:
        raise QueryError(f"{name} hasn't played a former team{' ' + _when(params['season']) if params.get('season') else ' yet'}.")
    rest = df[~pd.Series(former, index=df.index)]
    rec = lambda d: (int((d["wl"] == "W").sum()), int((d["wl"] == "L").sum()))
    w, l = rec(faced)
    rows = []
    for opp, g in faced.groupby("opp", sort=False):
        a, b = rec(g)
        rows.append({"former_team": nick(g["abbr"].iloc[-1], g["season"].iloc[-1]), "gp": len(g), "w": a, "l": b,
                     "win_pct": round(a / len(g), 3), "ppg": round(g["pts"].mean(), 1), "rpg": round(g["reb"].mean(), 1),
                     "apg": round(g["ast"].mean(), 1)})
    table = pd.DataFrame(rows).sort_values("gp", ascending=False).reset_index(drop=True)
    when = f" {_when(params['season'])}" if params.get("season") else ""
    analysis = []
    if len(table) > 1:
        analysis.append("By team: " + ", ".join(f"{r.w}-{r.l} against the {r.former_team}" for r in table.itertuples()) + ".")
    if not params.get("season") and not params.get("team"):
        unmet = [nick(own[df["mine"] == t].iloc[-1], df["season"][df["mine"] == t].iloc[-1]) for t in been
                 if t != df["mine"].iloc[-1] and t not in set(faced["opp"])]
        if unmet:
            analysis.append(f"He hasn't played the {' or the '.join(unmet)} since leaving.")
    rw, rl = rec(rest)
    analysis.append(f"He averaged {faced['pts'].mean():.1f} points in those games, against {rest['pts'].mean():.1f} in all others."
                    + (f" His teams won {_rate(w / (w + l))} of them and {_rate(rw / (rw + rl))} of the rest." if w + l and rw + rl else ""))
    return {"answer": f"{name}'s teams are {w}-{l} against his former teams{when}.", "analysis": analysis, "table": table,
            "data": {"wins": w, "losses": l}}


def expansion(params):
    """How new teams (or, kind "relocated", moved teams) did in their first
    years (engine/franchises.py)."""
    from engine import franchises as F
    moved = params.get("kind") == "relocated"
    with _connect() as conn:
        t = F.relocated(conn) if moved else F.expansion(conn)
    if t.empty:
        raise QueryError("Team results aren't loaded (run seed.py --teams).")
    y, best, worst = F.by_year(t), t.loc[t["win_pct"].idxmax()], t.loc[t["win_pct"].idxmin()]
    if moved:
        answer = (f"Moving hasn't been a quick fix: teams won {t['before'].mean():.0%} of their games the season before "
                  f"and {y[0]:.0%} in year one.")
        analysis = [f"By year {F.YEARS} it was {y[-1]:.0%}."]
    else:
        answer = (f"Expansion teams usually struggle: the {len(t)} so far won {y[0]:.0%} of their games in year one, "
                  f"about {y[0] * 82:.0f} wins in 82.")
        analysis = [f"By year {F.YEARS} it was {y[-1]:.0%}.",
                    f"The typical one first won more than it lost in year {F.typical(t['winning'])}."]
    analysis.append(f"The best start was the {best['season']} {best['team']} at {best['w']}-{best['l']}; "
                    f"the worst was {worst['w']}-{worst['l']}.")
    cols = {"team": "team", "season": "season", **({"left": "left"} if moved else {}), "w": "w", "l": "l",
            "win_pct": "win_pct", f"y{F.YEARS}": f"year_{F.YEARS}_pct"}
    table = t[list(cols)].rename(columns=cols).round(3).sort_values("win_pct", ascending=False).reset_index(drop=True)
    return {"answer": answer, "analysis": analysis, "table": table, "data": {}}


def _nicks(conn):
    """name(team, season) -> "Knicks", as the team was called that season."""
    from engine import champions
    names = champions.team_names(conn)
    return lambda t, season: ("Trail Blazers" if t == "POR" else
                              champions.team_name(names, t, season).split()[-1])


def christmas(params):
    """Finals rematches played on Christmas (engine/christmas.py)."""
    from engine import christmas as X
    with _connect() as conn:
        try:
            f = X.facts(conn)
        except pd.errors.DatabaseError:
            f = None
        if not f:
            raise QueryError("This needs team results and playoff games (seed.py --teams, --playoffs).")
        nick = _nicks(conn)
    if params.get("kind") == "odds":
        with _connect() as conn:
            o = X.odds(conn)
        if not o or not o["top"][False]["teams"]:
            raise QueryError("This needs team results and playoff games (seed.py --teams, --playoffs).")
        no, yes, any_ = o["top"][False], o["top"][True], o["all"][False]
        pct = lambda r, k: f"{r[k] / r['teams']:.0%}" if r["teams"] else "–"
        rows = [(f"Top {X.TOP}, no game", no), (f"Top {X.TOP}, had a game", yes), ("Any team, no game", any_),
                ("Any team, had a game", o["all"][True])]
        return {"answer": f"A top-five team left off Christmas has won the title {pct(no, 'titles')} of the time and made the "
                          f"Finals {pct(no, 'finals')}.",
                "analysis": [f"Top-five teams that did play won it {pct(yes, 'titles')} of the time and made the Finals "
                             f"{pct(yes, 'finals')}.", "Top five means by record on Christmas morning, since 2008.",
                             "The league picks teams it expects to be good, so the game itself may not matter."],
                "table": pd.DataFrame([{"teams": n, "seasons": r["teams"], "finals": r["finals"], "titles": r["titles"],
                                        "finals_pct": round(r["finals"] / max(r["teams"], 1), 3),
                                        "title_pct": round(r["titles"] / max(r["teams"], 1), 3)} for n, r in rows]), "data": {}}
    if params.get("kind") == "finalists":
        since = 2008            # five games every year from here on
        late = [r for r in f["unseen"] if r["year"] >= since]
        n = 2 * sum(int(s[:4]) >= since for s in f["seasons_done"])
        won = [r for r in late if r["role"] == "champion"]
        return {"answer": f"{len(late)} of {n} finalists since {since} had no Christmas game that season.",
                "analysis": ([f"{len(won)} still won the title: " + ", ".join(
                    f"the {nick(r['team'], r['season'])} in {r['season']}" for r in won) + "."] if won else [])
                + [f"Since {f['first']} it's {len(f['unseen'])} of {2 * len(f['seasons_done'])}. The league has played five games every "
                   f"Christmas since {since}, and fewer before."],
                "table": pd.DataFrame([{"season": r["season"], "team": nick(r["team"], r["season"]), "finals": r["role"]}
                                       for r in reversed(f["unseen"])]), "data": {}}
    done = [r for r in f["rematches"] if r["score"]]
    ahead = [r for r in f["rematches"] if not r["score"]]
    won = sum(r["champ_won"] for r in done)
    last = lambda r: f"{r['year'] - 1}-{str(r['year'])[-2:]}"
    answer = f"Christmas has had {len(done)} rematches of that year's Finals, the first in {done[0]['year']}." if done \
        else "Christmas hasn't had a rematch of that year's Finals."
    analysis = [f"The champion won {won} of the {len(done)}."] if done else []
    for r in ahead:
        analysis.append(f"This year's schedule has another: {nick(r['other'], last(r))} against {nick(r['champ'], last(r))}.")
    table = pd.DataFrame([{"christmas": r["year"], "champion": nick(r["champ"], last(r)),
                           "runner_up": nick(r["other"], last(r)), "score": r["score"] or "to be played",
                           "winner": "" if r["champ_won"] is None else
                           nick(r["champ"] if r["champ_won"] else r["other"], last(r))} for r in reversed(f["rematches"])])
    return {"answer": answer, "analysis": analysis, "table": table, "data": {}}


def series_recap(params):
    """What decided a Finals, or two teams' last playoff series (engine/recap.py).

    params: season (default: the last finished one), or teams [a, b].
    """
    from engine import recap as R
    with _connect() as conn:
        nick = _nicks(conn)
        r, teams = None, params.get("teams")
        try:
            if teams:
                for y in ([int(params["season"][:4])] if params.get("season") else
                          range(int(CURRENT_SEASON[:4]) - 1, 1945, -1)):
                    r = R.series(conn, *teams, f"{y}-{str(y + 1)[-2:]}")
                    if r and (r["round"] == "Finals" or not params.get("finals")):
                        break
                    r = None
            else:
                last = int(CURRENT_SEASON[:4]) - 1
                r = R.finals(conn, params.get("season") or f"{last}-{str(last + 1)[-2:]}")
        except pd.errors.DatabaseError:
            raise QueryError("Playoff games aren't loaded (run seed.py --playoffs).")
    if not r:
        raise QueryError("No series between those two is stored." if teams else "That Finals isn't in this data.")
    name = lambda t: nick(t, r["season"])
    answer = f"The {name(r['winner'])} beat the {name(r['loser'])} {r['w']}-{r['l']} in the {R.year(r['season'])} {r['round']}."
    table = pd.DataFrame([{"game": i, "date": g["date"], "winner": name(g["winner"]), "score": f"{g['w']}-{g['l']}",
                           "top_scorers": ", ".join(g["scorers"])} for i, g in enumerate(r["games"], 1)])
    return {"answer": answer, "analysis": R.lines(r, name), "table": table, "data": {}}


def _record_without(player, df, season, lead="with"):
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
    tg["date"] = _dates(tg["game_date"]).dt.strftime("%Y-%m-%d")
    if len(mine) < len(df):      # traded here: games from before he arrived aren't ones he missed
        tg = tg[tg["date"] >= mine["game_date"].min()]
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
        return f"outscored opponents by {m:.1f} a game" if m >= 0 else f"were outscored by {-m:.1f} a game"
    when, are = _when(season), "are" if so_far else "were"
    rows = [{"split": f"With {player['full_name'].split()[-1]}", "gp": w1 + l1, "w": w1, "l": l1,
             "win_pct": p1, "margin": round(float(w_df["plus_minus"].mean()), 1) if len(w_df) else None}]
    if len(wo):
        w2, l2, p2 = rec(wo)
        answer = f"The {name} {are} {w1}-{l1} with {first} {when} and {w2}-{l2} without him."
        with_, without = edge_of(w_df), edge_of(wo)
        if with_.split(" by ")[0] == without.split(" by ")[0]:
            without = "by " + without.split(" by ")[1]       # don't say "outscored opponents" twice
        analysis = [f"They {with_} with him and {without} without him."]
        if lead == "without":
            answer = f"The {name} {are} {w2}-{l2} without {first} {when} and {w1}-{l1} with him."
        rows.insert(0 if lead == "without" else 1,
                    {"split": f"Without {player['full_name'].split()[-1]}", "gp": w2 + l2, "w": w2, "l": l2,
                     "win_pct": p2, "margin": round(float(wo["plus_minus"].mean()), 1)})
        if len(wo) < 5:
            analysis.append(f"Small sample: he missed {len(wo)} game{'s' if len(wo) != 1 else ''}.")
    else:
        answer = f"The {name} {are} {w1}-{l1} with {first} {when}."
        if lead == "without":
            answer = (f"{first} {'hasn’t missed' if so_far else 'didn’t miss'} a {name} game {when}, "
                      f"so there's no record without him.")
        analysis = [f"They {edge_of(w_df)}, and he {'hasn’t' if so_far else 'didn’t'} miss{'ed' if so_far else ''} a game."]
    if len(mine) < len(df):
        analysis.append(f"He also played {len(df) - len(mine)} games for another team.")
    return {"answer": answer, "analysis": analysis, "table": pd.DataFrame(rows)}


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
                          f"{_cond_text(conditions)}{_describe_filters(params)}.",
                "table": None, "data": {"longest": 0, "current": 0}}

    longest = max(runs, key=lambda g: len(g[1]))[1]
    current = 0
    for value in reversed(hit.tolist()):
        if not value:
            break
        current += 1

    shown = list(dict.fromkeys(["pts", "reb", "ast", *_split_double(conditions)[0]]))
    answer = (f"{player['full_name']}'s longest streak of games with "
              f"{_cond_text(conditions)}{_describe_filters(params)} is {len(longest)}.")
    ends = [_date_text(longest["game_date"].iloc[i]) for i in (0, -1)]
    return {"answer": answer,
            "analysis": [f"It ran from {ends[0]} to {ends[1]}." if len(longest) > 1 else f"It came on {ends[0]}.",
                         f"His current streak is {current}."],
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
    wins = int(last["wl"].eq("W").sum())

    if len(last) == 1:
        g = last.iloc[0]
        line = _and(_stat_text(s, v) if s in PCT_STATS else
                    f"{v:g} {STAT_WORDS.get(s, STAT_LABELS.get(s, s))}" for s, v in averages.items())
        answer = f"{player['full_name']} had {line} in his last game{_describe_filters(params)}."
        analysis = [f"A {'win' if g['wl'] == 'W' else 'loss'}, {g['matchup']} on {_date_text(g['game_date'])}."]
    else:
        ends = [_date_text(last["game_date"].iloc[i]) for i in (0, -1)]
        answer = (f"{player['full_name']} averaged {_stat_line(averages)} over his last {len(last)} games"
                  f"{_describe_filters(params)}.")
        analysis = [f"His team went {wins}-{len(last) - wins} in them, {ends[0]} to {ends[1]}."]
    shown = [s for s in stats if s not in PCT_STATS] or ["pts"]
    return {"answer": answer, "analysis": analysis,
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
    unit = STAT_LABELS.get(stat, stat.upper()) if per == "game" else STAT_WORDS.get(stat, stat)
    scope = f"the {_nick(params['team'])}" if params.get("team") else "the NBA"
    fmt = (lambda v: f"{int(v):,}") if value_col == stat and stat not in PCT_STATS and stat != "ts_pct" else \
        (lambda v: f"{v * 100:.1f}") if stat in PCT_STATS or stat == "ts_pct" else (lambda v: f"{v:.1f}")
    answer = _leader_sentence(df, value_col, unit, _when(season), scope, fmt, bool(params.get("ascending")))
    analysis = []
    minimums = ([f"{min_games}+ games"] if min_games else []) + \
        ([f"{params['min_minutes']}+ minutes a game"] if params.get("min_minutes") else []) + \
        [f"{v}+ {STAT_WORDS.get(k, k)}" for k, v in (params.get("min") or {}).items()]
    if minimums:
        analysis.append(f"Players with {_and(minimums)}.")
    board = stat if stat in ("pts", "reb", "ast", "stl", "blk", "fg3m", "oreb", "dreb", "tov", "min",
                             "fg_pct", "fg3_pct", "ft_pct", "plus_minus", "ts_pct") else None
    return {"answer": answer, "analysis": analysis, "table": table,
            "data": {"leader": top["player_name"], "value": float(top[value_col]),
                     "leaders": {"stat": board, "scope": "season", "per": per} if board and not params.get("team") else None}}


def _tied_with_leader(df, value_col, fmt):
    """Names after the leader whose value shows the same as his when rounded."""
    shown = df[value_col].map(fmt)
    return list(df.loc[(shown == shown.iloc[0]) & (df.index > df.index[0]), "player_name"])


def _leader_sentence(df, value_col, unit, when, scope, fmt, lowest=False):
    """"Trae Young leads the NBA with 8.9 APG this season." When the next player
    shows the same number, say so: a true tie, or the leader's edge in more
    decimals ("8.94 APG this season, just ahead of Davion Mitchell's 8.91")."""
    name, value = df["player_name"].iloc[0], df[value_col].iloc[0]
    if lowest:
        return f"{name} has the lowest {unit} on {scope} {when}: {fmt(value)}." if scope != "the NBA" else \
            f"{name} has the lowest {unit} in the NBA {when}: {fmt(value)}."
    tied = _tied_with_leader(df, value_col, fmt)
    if not tied:
        return f"{name} leads {scope} with {fmt(value)} {unit} {when}."
    second = df[value_col].iloc[1]
    if abs(value - second) < 1e-9:
        return f"{_and([name, *tied[:2]])} are tied for {_possessive(scope)} lead with {fmt(value)} {unit} {when}."
    fine = (lambda v: f"{v * 100:.2f}") if unit.endswith("%") else (lambda v: f"{v:.2f}")
    return f"{name} leads {scope} with {fine(value)} {unit} {when}, just ahead of {_possessive(tied[0])} {fine(second)}."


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

    records, totals, rates, shot = [], [], [], []
    where = {"fg_pct": "from the field", "fg3_pct": "from three", "ft_pct": "at the line"}
    for stat in stats:
        if stat in PCT_STATS:
            made, att = PCT_STATS[stat]
            value = row[made] / row[att] if row[att] else float("nan")
            records.append({"stat": stat, "total": f"{int(row[made])}/{int(row[att])}",
                            "per_game": None, "pct": round(value, 3)})
            shot.append(f"{_fmt(stat, value)} {where[stat]}")
        else:
            per_game = row[stat] / gp if gp else float("nan")
            records.append({"stat": stat, "total": int(row[stat]),
                            "per_game": round(per_game, 1), "pct": None})
            totals.append(f"{int(row[stat]):,} {STAT_WORDS.get(stat, 'minutes' if stat == 'min' else stat)}")
            rates.append(f"{per_game:.1f}")
    scope = _describe_filters(params) or " in his career"
    bits = ([f"has {_and(totals)}"] if totals else []) + ([f"shot {_and(shot)}"] if shot else [])
    answer = f"{player['full_name']} {' and '.join(bits)}{scope}"
    if len(totals) == 1 and not shot:
        # "career points per game" lands here too, so a single stat gets both
        answer += f", {rates[0]} per game"
    analysis = [f"Over {gp:,} regular-season games"
                + (f", that's {_and(rates)} per game" if len(rates) > 1 or (rates and shot) else "") + "."]
    return {"answer": answer + ".", "analysis": analysis, "table": pd.DataFrame(records), "data": {"games": gp}}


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
        parts.append(_when(params["season"]))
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
    note = "Superstars here means All-NBA selections." if params.get("superstars") else ""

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

        answer = (f"{verdict}: All-NBA players{scope} averaged {recent:.1f} years old over the last 5 seasons, "
                  f"vs. {before:.1f} before.")
        analysis = [note, f"The oldest era was the {oldest_era['era']} at {oldest_era['avg_age']:.1f}; "
                          f"the youngest was the {youngest_era['era']} at {youngest_era['avg_age']:.1f}."]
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
                answer = (f"Only at the far end: the average star is {recent:.1f} over the last 5 seasons, "
                          f"vs. {before:.1f} before.")
                analysis = [note, far[0].upper() + far[1:].rstrip(".") + "."]
                table = pd.DataFrame([{"group": g["label"], "now": g["now"], "before": g["before"],
                                       "change": g["diff"], "recent_seasons": g["recent_span"],
                                       "since": g["since"]} for g in groups])
                return {"answer": answer, "analysis": analysis, "table": table,
                        "data": {"recent": recent, "before": before, "story": "stars_age",
                                 "chart": {"type": "multiples", "unit": "avg age", "groups": groups}}}
        return {"answer": answer, "analysis": analysis, "table": by_decade,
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
        answer = f"The {view} All-NBA selection{scope} was {top['player_name']}, at {top['age']:.1f}."
        return {"answer": answer, "analysis": [note, f"He made the {top['team']} team in {top['season']}."],
                "table": table, "data": {}}

    if view == "season":
        season = df.sort_values("age", ascending=False)
        table = season[["player_name", "team", "age"]].reset_index(drop=True)
        aged = season.dropna(subset=["age"])
        answer = f"The All-NBA teams{scope} averaged {aged['age'].mean():.1f} years old."
        old, young = aged.iloc[0], aged.iloc[-1]
        return {"answer": answer,
                "analysis": [f"The oldest was {old['player_name']} at {old['age']:.1f}; "
                             f"the youngest was {young['player_name']} at {young['age']:.1f}."],
                "table": table, "data": {}}

    if view == "player":
        counts = df["team"].value_counts()
        by_team = _and(f"{counts[t]} {label}" for t, label in
                       (("1st", "first team"), ("2nd", "second team"), ("3rd", "third team"))
                       if t in counts)
        first, last = df["season"].min(), df["season"].max()
        filters = _all_nba_scope({k: v for k, v in params.items() if k != "_player_name"})
        answer = f"{params['_player_name']} has {len(df)} All-NBA selection{'s' if len(df) != 1 else ''}{filters}."
        table = df.sort_values("season")[["season", "team", "age"]].reset_index(drop=True)
        return {"answer": answer, "analysis": [f"{by_team}, {_span(first, last)}."],
                "table": table, "data": {"count": len(df)}}

    if view == "most":
        counts = (df.assign(first=df["team"].eq("1st"))
                    .groupby("player_name", as_index=False)
                    .agg(selections=("team", "size"), first_team=("first", "sum"),
                         first_season=("season", "min"), last_season=("season", "max"))
                    .sort_values(["selections", "first_team"], ascending=False)
                    .head(limit).reset_index(drop=True))
        counts.insert(0, "rank", range(1, len(counts) + 1))
        top = counts.iloc[0]
        answer = f"{top['player_name']} has the most All-NBA selections{scope}: {top['selections']}."
        return {"answer": answer, "analysis": [f"{top['first_team']} of them are first team."],
                "table": counts, "data": {}}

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
    answer = f"Retired All-NBA players{scope} played {retired['seasons'].mean():.1f} seasons on average."
    analysis = [note, f"Careers were longest for players first named in the {longest['first_all_nba']}, at "
                      f"{longest['avg_seasons']:.1f}, and shortest for the {shortest['first_all_nba']}, at "
                      f"{shortest['avg_seasons']:.1f}.", "Active players aren't counted."]
    chart = {"x": by_decade["first_all_nba"].tolist(),
             "y": by_decade["avg_seasons"].tolist(),
             "y_label": "Average career length (seasons)", "type": "bar"}
    return {"answer": answer, "analysis": analysis, "table": by_decade, "data": {"chart": chart}}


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

    analysis = []
    if params.get("player"):
        player = _resolve_player(params["player"])
        row = board[board["player_id"] == player["id"]]
        if row.empty:
            last = board.iloc[-1]
            me = None if is_pct else _career_standing(stat, player["id"])
            if not me:
                answer = f"{player['full_name']} isn't in the all-time top 25 in {words}."
                analysis.append(f"#25 is {last['player_name']} with {fmt(last['value'])}.")
            else:
                gap = float(last["value"]) - me["total"]
                answer = f"{player['full_name']} is #{me['rank']} all-time in {words} with {fmt(me['total'])}."
                analysis.append(f"He's {fmt(gap)} short of the top 25, where {last['player_name']} has {fmt(last['value'])}.")
                if me["active"] and me["per_game"] > 0:
                    games = gap / me["per_game"]
                    seasons = games / 70
                    analysis.append(f"At his career {me['per_game']:.1f} a game, that's about {_round_games(games)} more games"
                                    + (f", or {seasons:.0f} seasons." if seasons >= 1.5 else "."))
                table = pd.concat([table.head(int(params.get("limit", 25))), pd.DataFrame([{
                    "rank": me["rank"], "player_name": player["full_name"],
                    stat: int(me["total"]), "active": bool(me["active"])}])], ignore_index=True)
                return {"answer": answer, "analysis": analysis, "table": table, "data": {}}
        else:
            r = row.iloc[0]
            answer = f"{player['full_name']} is #{int(r['rank'])} all-time in {words} with {fmt(r['value'])}."
            if int(r["rank"]) > 1:
                analysis.append(f"#1 is {holder['player_name']} with {fmt(holder['value'])}.")
        return {"answer": answer, "analysis": analysis,
                "table": table.head(int(params.get("limit", 25))), "data": {}}

    if not params.get("chase") or is_pct:
        answer = f"{holder['player_name']} is the all-time leader in {words} with {fmt(holder['value'])}."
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
    record_text = f"{_possessive(holder['player_name'])} {fmt(record)} {words}"
    analysis = []
    if able.empty:
        answer = f"Unlikely: no active player is on pace to pass {record_text}."
    else:
        best = able.iloc[0]
        years, age_at = best["seasons_needed"], best["age_at_record"]
        verdict = ("Likely" if years <= 3 and (age_at or 0) <= 38 else
                   "Possibly" if years <= 6 and (age_at or 0) <= 39 else "Unlikely")
        answer = f"{verdict}: {best['player_name']} is the closest to {record_text}, {best['behind']:,} behind."
        analysis.append(f"At his recent {best['per_season']:,.0f} a season he'd get there in about {years:.1f} seasons"
                        + (f", at {age_at:.0f}." if age_at else "."))
    if holder["active"] and holder_pace:
        analysis.append(f"{holder['player_name']} is still adding about {holder_pace:,.0f} a season, so the target will rise.")
    analysis.append("Only players already in the all-time top 25 are considered.")
    return {"answer": answer, "analysis": analysis, "table": chase, "data": {"record": record}}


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
    odds = f"about a {anyone:.0%} chance" if anyone >= 0.01 else f"a chance {_odds_text(anyone)}"
    answer = (f"{verdict}: {odds} that anyone playing today passes {_possessive(holder['player_name'])} "
              f"{fmt(record)} {words}.")
    analysis = [f"The best placed is {best['player']}, at {_odds_text(best['chance'])}. Careers like his end "
                f"around {fmt(best['projected_final'])}."]
    if holder["active"]:
        analysis.append(f"{holder['player_name']} is still playing, so the real target is about {fmt(target)}."
                        if target > record + 1 else
                        f"{holder['player_name']} is still playing, so the target can rise.")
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
    return {"answer": answer, "analysis": analysis, "table": chase, "data": {"record": record, "method": method,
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
        return f"under 1%, about 1 in {round(1 / p, -1 if p > 0.004 else -2):,.0f}"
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
    answer = f"{name}'s chance of passing {record}: {_odds_text(p)}."
    analysis = [f"He had {fmt(o['total'])} through last season, his {_ordinal(seasons_in)}. Careers like his end around "
                f"{fmt(o['final_median'])}, and 1 in 10 reach {fmt(o['final_p90'])}."]
    if o["holder_active"] and o["target_median"] > float(holder["value"]) + 1:
        analysis.append(f"{holder['player_name']} is still playing, so the target is his projected "
                        f"final total, about {fmt(o['target_median'])}.")
    elif o["holder_active"]:
        analysis.append(f"{holder['player_name']} is still playing, so the target may still rise.")
    if o["median_year"] and o["p_pass"] >= 0.01:
        analysis.append(f"If he gets there, it's typically around {o['median_year']:.0f}.")
    table = pd.DataFrame([
        {"measure": "now", stat: round(o["total"])},
        {"measure": "projected final, median", stat: round(o["final_median"])},
        {"measure": "projected final, 90th percentile", stat: round(o["final_p90"])},
        {"measure": "target", stat: round(o["target_median"])},
    ])
    return {"answer": answer, "analysis": analysis, "table": table,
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
    hi_text = "never within a century" if math.isinf(hi) else f"{hi:.0f}"
    if math.isinf(med):
        answer = f"Probably not this century: most simulated futures never pass {record}."
        analysis = []
    else:
        answer = f"Around {now + med:.0f}, about {med:.0f} years from now."
        analysis = [f"That's the midpoint of simulated futures for passing {record}. "
                    f"The 80% range is {lo:.0f} years to {hi_text}{'' if math.isinf(hi) else ' years'}."]
    actives = {k: v for k, v in r["sources"].items() if k != "a player not in the league yet"}
    if actives:
        top = max(actives, key=actives.get)
        analysis.append(f"Someone already in the league gets there first in {sum(actives.values()):.0%} of futures, "
                        f"most often {top}.")
    else:
        analysis.append("It falls to a player who isn't in the league yet.")
    if r["holder_active"]:
        analysis.append(f"{holder['player_name']} is still adding to it"
                        + (f"; the target is his projected {fmt(r['target_median'])}."
                           if r["target_median"] > float(holder["value"]) + 1 else ", so the target will rise."))
    if stat == "fg3m":
        analysis.append("Three-point rates are still rising, so treat this one loosely.")
    table = pd.DataFrame([{"by": str(y), "chance": v} for y, v in r["p_by"].items()]
                         + ([{"by": "never in 100 years", "chance": r["p_never"]}] if r["p_never"] else []))
    chart = {"type": "horizon", "record": record, "now": now,
             "curve": [c for c in r["curve"] if c["year"] <= now + 80],
             "median_year": None if math.isinf(med) else now + med}
    return {"answer": answer, "analysis": analysis, "table": table,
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
    causes = sorted([("fewer rebounds to grab", eff["available"]),
                     ("fewer minutes", eff["top_mpg"])], key=lambda c: c[1])
    answer = f"Mostly {causes[0][0]} and {causes[1][0]}, not smaller players."
    analysis = [
        f"The top {RB.TOP_N} rebounders averaged {a['top_rpg']:.1f} a game in the {then} and {b['top_rpg']:.1f} over {now}.",
        f"Fewer shots miss, so rebounds available fell from {a['available']:.0f} to {b['available']:.0f} a game. "
        f"Their minutes fell from {a['top_mpg']:.0f} to {b['top_mpg']:.0f}.",
        f"They grab a bigger share while on the floor, {b['share_on_floor']:.1%} against {a['share_on_floor']:.1%}, "
        f"and they're about as tall: {RB.height_text(b['height_top'])} now, {RB.height_text(a['height_top'])} then."]
    with _connect() as conn:
        p36 = RB.per36_by_decade(conn, current=CURRENT_SEASON)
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
            {"factor": f"20-rebound games per 1,000 team games, {RB.THEN} to 2020s",
             "then": round(float(p36.iloc[0]["raw_rate"]), 1), "now": round(float(p36.iloc[-1]["raw_rate"]), 1)},
            {"factor": f"20-per-36 games per 1,000 team games, {RB.P36_MIN}+ minutes",
             "then": round(float(p36.iloc[0]["per36_rate"]), 1), "now": round(float(p36.iloc[-1]["per36_rate"]), 1)}])],
            ignore_index=True)
    return {"answer": answer, "analysis": analysis, "table": table, "data": {"chart": chart, "effects": eff}}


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
    answer = f"{it['when']}, about {years:.0f} years from now." if soon else f"{it['when']}."
    table = pd.DataFrame([{"by": y, "chance": c} for y, c in it["chances"].items()])
    return {"answer": answer, "analysis": [it["summary"]], "table": table,
            "data": {"method": it["method"], "projection": it}}


# ---------------------------------------------------------------- coaches

_COACH_CACHE = {}


def _coach_frames():
    """coach_games and coach_stints (engine/coaches.py), loaded once per day."""
    from engine import coaches as C
    day = datetime.date.today().isoformat()
    kept = _COACH_CACHE.get(day)        # held here: another question may clear the cache (engine/memory.py)
    if kept is None:
        with _connect() as conn:
            kept = C.load(conn)
        _COACH_CACHE.clear()
        _COACH_CACHE[day] = kept
    return kept


def _ordinal(n):
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _span(first, last):
    """'1996-97 to 2025-26', or one season when they match."""
    return first if first == last else f"{first} to {last}"


def _wl(w, l):
    return f"{int(w):,}-{int(l):,}"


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
        gone = "has gone" if c["season"].max() == CURRENT_SEASON else "went"
        answer = f"{name} {gone} {_wl(w, n - w)}{f' with {team_name}' if team_name else ''}."
        analysis = [f"That's {_rate(w / n)} over {n:,} regular-season games, {_span(c['season'].min(), c['season'].max())}."]
        if not team_name:
            analysis.append((f"All with {teams['team'].iloc[0]}" if len(teams) == 1 else f"He coached {len(teams)} teams")
                            + f", and ranks {_ordinal(rank)} all-time in wins.")
        table = teams[["team", "first", "last", "games", "wins", "losses", "pct"]].rename(
            columns={"first": "from", "last": "to"})
        return {"answer": answer, "analysis": analysis, "table": table, "data": {"method": method}}

    if kind == "head_to_head":
        a, b = params["coaches"]
        h = S.head_to_head(cg, a, b)
        if not h["games"]:
            raise QueryError(f"{a} and {b} never coached against each other in the regular season.")
        lead = (f"{a} leads {b} {h['a_wins']}-{h['b_wins']}" if h["a_wins"] > h["b_wins"] else
                f"{b} leads {a} {h['b_wins']}-{h['a_wins']}" if h["b_wins"] > h["a_wins"] else
                f"{a} and {b} are even at {h['a_wins']}-{h['b_wins']}")
        analysis = [f"Over {h['games']} regular-season meeting{'' if h['games'] == 1 else 's'}, {_span(h['first'], h['last'])}."]
        table = pd.DataFrame([{"coach": a, "wins": h["a_wins"]}, {"coach": b, "wins": h["b_wins"]}])
        return {"answer": lead + ".", "analysis": analysis, "table": table, "data": {"method": method}}

    if kind == "tenure":
        g = scoped.groupby(["coach", "team_id"]).agg(team=("team", "last"), games=("win", "size"),
                                                    wins=("win", "sum"), first=("season", "min"),
                                                    last=("season", "max")).reset_index()
        g["seasons"] = g.apply(lambda r: int(r["last"][:4]) - int(r["first"][:4]) + 1, axis=1)
        g = g.sort_values("games", ascending=False).head(10)
        top = g.iloc[0]
        answer = (f"{top['coach']} has the longest run " + (f"in {team_name[4:]} history" if team_name else "with one team")
                  + f": {top['seasons']} season{'' if top['seasons'] == 1 else 's'}{'' if team_name else ' with ' + top['team']}.")
        analysis = [f"{top['games']:,} regular-season games, {_span(top['first'], top['last'])}."]
        table = g[["coach", "team", "first", "last", "seasons", "games", "wins"]].rename(
            columns={"first": "from", "last": "to"})
        return {"answer": answer, "analysis": analysis, "table": table, "data": {"method": method}}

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
        beyond = sm["beyond"] * 100
        answer = ("Not really: firing a coach mid-season makes no real difference." if abs(sm["beyond"]) < 0.015 else
                  f"{'Yes' if beyond > 0 else 'No'}: a mid-season coaching change {'adds' if beyond > 0 else 'costs'} about "
                  f"{abs(beyond):.1f} points of win percentage.")
        analysis = [f"Those teams won {sm['before']:.1%} before and {sm['after']:.1%} after, a change of "
                    f"{sm['change'] * 100:+.1f} points. Similar teams that kept their coach moved "
                    f"{sm['expected'] * 100:+.1f}."]
        if team_id:
            ids = cg.drop_duplicates(["season", "team"]).set_index(["season", "team"])["team_id"]
            ch = ch[[ids.get((a, b)) == team_id for a, b in zip(ch["season"], ch["team"])]]
        rows = ch
        rows = rows.tail(10).iloc[::-1]
        if team_name and rows.empty:
            analysis.append(f"The {team_name[4:]} have had no mid-season change in this data.")
        table = pd.DataFrame({"season": rows["season"], "team": rows["team"], "out": rows["out"],
                              "in": rows["in"], "won before": rows["before"].map("{:.0%}".format),
                              "won after": rows["after"].map("{:.0%}".format)})
        return {"answer": answer, "analysis": analysis, "table": table,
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
            answer = (f"{_possessive(name)} new teams finished {abs(avg):.1f} points a game "
                      f"{'better' if avg >= 0 else 'worse'} than expected.")
            analysis = [f"That's over {len(mine)} first season{'s' if len(mine) > 1 else ''} with a new team, "
                        "against what the team's previous margin predicted."]
            table = pd.DataFrame({"season": mine["season"], "team": mine["team"],
                                  "before": mine["prev_margin"].round(1), "after": mine["margin"].round(1),
                                  "beyond expected": mine["beyond"].round(1)})
            return {"answer": answer, "analysis": analysis, "table": table, "data": {"method": method}}
        top, bottom = eff.head(5), eff.tail(3)
        answer = (f"{top.iloc[0]['coach']} did the most for new teams: {top.iloc[0]['beyond']:+.1f} points a "
                  "game beyond expectation.")
        analysis = [f"That's across {top.iloc[0]['arrivals']} arrivals.",
                    f"{bottom.iloc[-1]['coach']} did the least, at {bottom.iloc[-1]['beyond']:+.1f}."]
        rows = pd.concat([top, bottom])
        table = pd.DataFrame({"coach": rows["coach"], "arrivals": rows["arrivals"],
                              "beyond expected": rows["beyond"].round(1),
                              "teams": rows["teams"].map(lambda t: ", ".join(dict.fromkeys(t)))})
        return {"answer": answer, "analysis": analysis, "table": table, "data": {"method": method}}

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
        answer = f"{top['coach']} has the best winning percentage of any {who}: {_rate(top['pct'])}."
        analysis = [f"He's {_wl(top['wins'], top['losses'])}. Coaches with 400+ games."]
    elif sort == "games":
        answer = f"{top['coach']} has coached the most games of any {who}: {top['games']:,}."
        analysis = [f"He's {_wl(top['wins'], top['losses'])} in them."]
    else:
        answer = f"{top['coach']} has the most regular-season wins of any {who}: {top['wins']:,}."
        analysis = [f"Against {top['losses']:,} losses, a {_rate(top['pct'])} winning percentage."]
    table = pd.DataFrame({"coach": car["coach"], "wins": car["wins"], "losses": car["losses"],
                          "pct": car["pct"].round(3), "from": car["first"], "to": car["last"],
                          "teams": car["teams"].map(", ".join)})
    return {"answer": answer, "analysis": analysis, "table": table, "data": {"method": method}}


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
            raise QueryError(f"{player['full_name']} hasn't played {_when(season)}.")
        row = hit.iloc[0]
        rank = int((df[stat] > row[stat]).sum()) + 1
        answer = f"{player['full_name']} has {count(int(row[stat]))} {_when(season)}"
        if row[stat] > 0:
            ties = int((df[stat] == row[stat]).sum())
            answer += (", the most in the league" if rank == 1 and ties == 1 else
                       f", {'tied for ' if ties > 1 else ''}{_ordinal(rank)} in the league")
        others = [count(int(row[c]), c) for c in D.LABELS if c != stat]
        analysis = [f"He also has {_and(others)}, in {int(row['gp'])} games."]
        table = hit[["player_name", "team", "gp", "tech", "flagrant", "ejections"]].reset_index(drop=True)
        return {"answer": answer + ".", "analysis": analysis, "table": table,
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
        return {"answer": f"No one has any {label} {_when(season)} yet.", "table": table, "data": {}}
    leaders = table[table[stat] == top[stat]]
    names = _and(leaders["player_name"]) if len(leaders) <= 3 else f"{len(leaders)} players"
    verb = "lead" if len(leaders) > 1 else "leads"
    scope = f"the {_nick(params['team'])}" if params.get("team") else "the league"
    with_one = int((df[stat] > 0).sum())
    answer = f"{names} {verb} {scope} with {count(int(top[stat]))} {_when(season)}."
    analysis = [f"{with_one} {'player has' if with_one == 1 else 'players have'} at least one."]
    if stat == "tech":
        analysis.append("A player is suspended one game at 16, and again every two after.")
    return {"answer": answer, "analysis": analysis, "table": table,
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
    g["date"] = _dates(g["game_date"])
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
        scope = _when(season)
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
        answer = (f"The {name(row)} are {int(row['wins'])}-{int(row['losses'])} this season." if so_far else
                  f"The {season} {name(row)} went {int(row['wins'])}-{int(row['losses'])}.")
        analysis = [("The best record in the league" if rank == 1 else f"{_ordinal(rank)} of {len(league)} teams")
                    + (f", outscoring opponents by {row['net']:.1f} a game." if row["net"] >= 0 else
                       f", outscored by {-row['net']:.1f} a game.")]
        if not so_far:
            all_time = everyone[everyone["season"] != CURRENT_SEASON]
            ever = int((all_time["pct"] > row["pct"]).sum()) + 1
            tied = int((all_time["pct"] == row["pct"]).sum()) > 1
            if ever <= 25:
                analysis.append(f"That's {'tied for ' if tied else ''}the "
                                f"{'' if ever == 1 else _ordinal(ever) + '-'}best record ever.")
            with _connect() as conn:
                champ = conn.execute("SELECT team FROM champions WHERE season = ?",
                                     (season,)).fetchone() if conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE name = 'champions'").fetchone() else None
            # the playoffs, from the players' playoff games
            po = _team_playoffs(row["team"], season)
            if champ and champ[0] == row["team"]:
                analysis.append("They won the championship" + (f", going {po['w']}-{po['l']} in the playoffs." if po else "."))
            elif po:
                finals = champ and po["last_opp"] == champ[0]
                analysis.append(f"They went {po['w']}-{po['l']} in the playoffs and lost {'the Finals ' if finals else ''}to the "
                                f"{name({'team': po['last_opp'], 'season': season})}.")
            else:
                analysis.append("They missed the playoffs.")
        leaders = _team_leaders(row["team"], season)
        if leaders:
            analysis.append("Leading scorers: " + "; ".join(f"{n}, {v:.1f}" for n, v in leaders) + ".")
        out = pd.DataFrame([{"season": season, "team": row["team"], "team_name": name(row),
                             "wins": int(row["wins"]), "losses": int(row["losses"]),
                             "pct": round(float(row["pct"]), 3), "net": round(float(row["net"]), 1),
                             "league_rank": rank}])
        return {"answer": answer, "analysis": analysis, "table": out,
                "data": {"wins": int(row["wins"]), "losses": int(row["losses"])}}
    table = table.sort_values(["pct", "wins"], ascending=kind == "worst")
    top = table.head(int(params.get("limit", 10))).reset_index(drop=True)
    out = top[["season", "team", "wins", "losses", "pct", "net"]].copy()
    out.insert(0, "rank", range(1, len(out) + 1))
    out["pct"] = out["pct"].round(3)
    out["net"] = out["net"].round(1)

    lead = top.iloc[0]
    rec = lambda r: f"{int(r['wins'])}-{int(r['losses'])}"
    adjective = "best" if kind == "best" else "worst"
    if params.get("team"):
        abbr = params["team"].upper()
        franchise = champions.team_name(names, abbr, CURRENT_SEASON)
        if franchise == abbr and abbr in TEAMS:
            franchise = TEAMS[abbr][0].title()
        answer = f"The {_possessive(franchise)} {adjective} regular season is {rec(lead)}, {_when(lead['season'])}"
        if name(lead) != franchise:
            answer += f" as the {name(lead)}"
        answer += "."
    elif season:
        answer = f"The {name(lead)} have the {adjective} record {scope}: {rec(lead)}." if season == CURRENT_SEASON else \
            f"The {name(lead)} had the {adjective} record {scope}: {rec(lead)}."
    else:
        answer = f"The {adjective} regular-season record ever is {rec(lead)}, by the {lead['season']} {name(lead)}."
    analysis = []
    out.insert(3, "team_name", [name(r) for _, r in top.iterrows()])
    if not season and not params.get("team"):
        analysis.append("Ranked by winning percentage; this season isn't counted until it ends.")
    return {"answer": answer, "analysis": analysis, "table": out,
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
            f"; PER starts in {P.FIRST_PER_SEASON}" if by == "per" else "") + ".")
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

    value = lambda r: _rate(r["ts_pct"]) if by == "ts_pct" else f"{r[by]:.1f}"
    top = q.iloc[0]
    label = PLAYOFF_STATS[by]
    who = top["player_name"] if not player else player["full_name"]
    answer = (f"{_possessive(who)} best playoff run by {label} was {top['season']}, at {value(top)}." if player else
              f"The best playoff run by {label} was {_possessive(who)} {value(top)} in {top['season']}.")
    analysis = [f"He averaged {top['pts_pg']:.1f} points on {_rate(top['ts_pct'])} true shooting over {int(top['gp'])} games, "
                f"and the {team(top).split()[-1]} {outcome(top)}."]
    if not player:
        reach = "reached the Finals" if params.get("finals") else "reached the conference finals"
        analysis.append(f"Players on teams that {reach}, with 8+ games at 25+ minutes"
                        + (f"; PER starts in {P.FIRST_PER_SEASON}" if by == "per" else "") + ".")
    out = q[["season", "player_name", "team", "gp", "per", "ts_pct", "game_score", "pts_pg",
             "reb", "ast"]].copy()
    out["reb"] = (q["reb"] / q["gp"]).round(1)
    out["ast"] = (q["ast"] / q["gp"]).round(1)
    out.insert(3, "result", [outcome(r) for _, r in q.iterrows()])
    out = out.round({"per": 1, "ts_pct": 3, "game_score": 1, "pts_pg": 1})
    out.insert(0, "rank", range(1, len(out) + 1))
    return {"answer": answer, "analysis": analysis, "table": out.reset_index(drop=True),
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
            live = r["season"] == CURRENT_SEASON
            answer = f"{_possessive(player['full_name'])} {label} {_when(r['season'])} {'is' if live else 'was'} {fmt(r[stat])}."
            analysis = [f"{int(r['g'])} games, {int(r['mp']):,} minutes" + (f", as of {asof}" if live and asof else "") + ".",
                        "From Basketball-Reference."]
            return {"answer": answer, "analysis": analysis, "table": row[cols + extra].reset_index(drop=True),
                    "data": {"value": float(r[stat])}}
        valid = mine[mine[stat].notna()]
        if valid.empty:
            raise QueryError(f"No {label} for {player['full_name']}"
                             + (f"; it starts in {A.FIRST_SEASON[stat]}" if stat in A.FIRST_SEASON else "") + ".")
        best = valid.loc[valid[stat].idxmax()]
        if stat in A.CUMULATIVE:
            total = valid[stat].sum()
            everyone = df[df[stat].notna()].groupby("key")[stat].sum().sort_values(ascending=False)
            rank = int((everyone > total).sum()) + 1
            answer = f"{player['full_name']} has {fmt(total)} career {label}, {_ordinal(rank)} all-time."
        else:
            career = (valid[stat] * valid["mp"]).sum() / valid["mp"].sum()
            answer = f"{_possessive(player['full_name'])} career {label} is {fmt(career)}."
        analysis = [f"His best season was {best['season']}, at {fmt(best[stat])}.",
                    "Regular season, from Basketball-Reference."]
        return {"answer": answer, "analysis": analysis, "table": mine[cols + extra].reset_index(drop=True),
                "data": {"best": best["season"]}}

    pool = df[df[stat].notna()]
    if params.get("mvp"):
        pool = pool.merge(mvp[["season", "bref_id"]], on=["season", "bref_id"])
        scope = "MVP season"
    else:
        pool = A.qualified(pool)
        scope = "season"
    current = None
    if params.get("season"):
        pool = pool[pool["season"] == params["season"]]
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
    answer = (f"{r['player']} {'has' if params['season'] == CURRENT_SEASON else 'had'} the {word} {label} "
              f"{_when(params['season'])}: {fmt(r[stat])}." if params.get("season") else
              f"The {word} {scope} by {label} is {_possessive(r['player'])} {r['season']}, at {fmt(r[stat])}.")
    analysis = []
    if current is not None and (current[stat] > r[stat]) != bool(params.get("ascending")):
        analysis.append(f"{current['player']} is at {fmt(current[stat])} this season, which isn't counted until it ends.")
    analysis.append("From Basketball-Reference"
                    + (f", as of {asof}" if params.get("season") == CURRENT_SEASON and asof else "")
                    + ("" if params.get("mvp") else "; seasons with about 1,500+ minutes")
                    + (f"; {label} starts in {A.FIRST_SEASON[stat]}" if stat in A.FIRST_SEASON and not params.get("season") else "")
                    + ".")
    out = top[cols + extra].reset_index(drop=True)
    out.insert(0, "rank", range(1, len(out) + 1))
    return {"answer": answer, "analysis": analysis, "table": out.rename(columns={"player": "player_name"}),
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
    answer = (f"The {me} are playing {first['opponent']} now." if live else
              f"The {me} play next {first['opponent']}, {first['date']} at {first['time']}.")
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
        answer, analysis = PV.factor_text(prof, a, b, k, short)
        from engine import team_profile as TP
        with _connect() as conn2:
            rep = TP.team_report(conn2, a)
        bt = TP.battle(rep, TP.FACTOR_BATTLE.get(k))
        if bt:
            analysis.append(f"The {short[a]} are {TP.record_text(bt)}.")
        if art:
            analysis.append(f"They play {art['time']}.")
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
        return {"answer": answer, "analysis": analysis, "table": pd.DataFrame(rows).rename(columns={"value": label}),
                "data": {"game": art["id"] if art else None}}
    if params.get("focus") == "stats":
        # "Mavericks vs 76ers key stats": this season's four factors, side by side
        with _connect() as conn:
            prof = PV.team_profiles(conn)
        if a not in prof.index or b not in prof.index:
            raise QueryError("Not enough games this season to compare them.")
        short = {t: name(t).split()[-1] for t in (a, b)}
        lines, rows, chart = PV.key_stats(prof, a, b, short)
        answer, analysis = lines[0], lines[1:]
        if art:
            analysis.append(f"They play {art['time']}.")
        return {"answer": answer, "analysis": analysis, "table": pd.DataFrame(rows),
                "data": {"chart": chart, "game": art["id"] if art else None}}
    if h2h.empty:
        raise QueryError(f"The {name(a)} and {name(b)} have never met.")
    aw = int((h2h["wl_a"] == "W").sum())
    bw = len(h2h) - aw
    answer = (f"The {name(a)} lead the {name(b)} {aw}-{bw} all-time." if aw > bw else
              f"The {name(b)} lead the {name(a)} {bw}-{aw} all-time." if bw > aw else
              f"The {name(a)} and {name(b)} are even all-time, {aw}-{bw}.")
    analysis = [f"That's over {len(h2h):,} regular-season games since {h2h['season'].min()}."]
    this = h2h[h2h["season"] == CURRENT_SEASON]
    if len(this):
        tw = int((this["wl_a"] == "W").sum())
        tl = len(this) - tw
        analysis.append(f"This season it's {tw}-{tl} {name(a)}." if tw >= tl else f"This season it's {tl}-{tw} {name(b)}.")
    if art:
        analysis.append(f"They play next {art['time']}.")
    last = h2h.head(10).copy()
    table = pd.DataFrame({
        "game_date": pd.to_datetime(last["game_date"]).dt.strftime("%Y-%m-%d"),
        "season": last["season"],
        "winner": [champions.team_name(names, r["team_a"] if r["wl_a"] == "W" else r["team_b"], r["season"])
                   for _, r in last.iterrows()],
        "score": [f"{int(max(r.pts_a, r.pts_b))}-{int(min(r.pts_a, r.pts_b))}" for r in last.itertuples()],
    })
    return {"answer": answer, "analysis": analysis, "table": table,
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

    def record_of(df):
        w = int((df["wl_a"] == "W").sum())
        return f"{w}-{len(df) - w}"

    def line(df):
        side = lambda c: (f"{df['pts_' + c].mean():.1f} points, {df['reb_' + c].mean():.1f} rebounds and "
                          f"{df['ast_' + c].mean():.1f} assists")
        return f"{la} averaged {side('a')}; {lb} {side('b')}."
    if len(reg):
        answer = f"{_possessive(la)} teams are {record_of(reg)} against {_possessive(lb)}."
        analysis = [line(reg)]
        if len(po):
            analysis.append(f"In the playoffs: {record_of(po)}. {line(po)}")
    else:
        answer = f"{_possessive(la)} teams are {record_of(po)} against {_possessive(lb)} in the playoffs."
        analysis = [line(po), "They never met in the regular season."]
    both = pd.concat([reg.assign(kind="regular"), po.assign(kind="playoffs")])
    both["date"] = _dates(both["game_date_a"])
    both = both.sort_values("date", ascending=False).head(15)
    table = pd.DataFrame({
        "game_date": both["date"].dt.strftime("%Y-%m-%d"), "type": both["kind"],
        "matchup": both["matchup_a"], "wl": both["wl_a"],
        f"{la.lower()}_pts": both["pts_a"], f"{lb.lower()}_pts": both["pts_b"]})
    return {"answer": answer, "analysis": analysis, "table": table.reset_index(drop=True),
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
    # the page shows the summary by the table, so the chart doesn't repeat it
    analysis, chart = chart["text"], {**chart, "text": None}
    pa, pb = sorted(chart["players"], key=lambda p: -p["pps"])
    answer = (f"{pa['name']} and {pb['name']} both score {pa['pps']:.2f} points per shot" if pa["pps"] == pb["pps"] else
              f"{pa['name']} scores {pa['pps']:.2f} points per shot to {_possessive(pb['name'])} {pb['pps']:.2f}")
    return {"answer": f"{answer}{f' {_when(season)}' if season else ''}.", "analysis": [analysis], "table": pd.DataFrame(rows),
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
    name = player["full_name"]
    rec = lambda r: f"{int(r['w'])}-{int(r['l'])}"
    po_rec = lambda r: f"{int(r['w_po'])}-{int(r['l_po'])}"
    if sort == "losses":
        answer = f"{_possessive(name)} teams have lost to the {top['team_name']} the most: {int(top['l_all'])} times."
        worst = t[t["gp"] >= 20].sort_values("win_pct")
        analysis = [f"They're {rec(top)} in the regular season"
                    + (f" and {po_rec(top)} in the playoffs" if top["w_po"] + top["l_po"] else "") + "."]
        if len(worst):
            worst = worst.iloc[0]
            analysis.append(f"By win rate, the toughest is the {worst['team_name']}, at {rec(worst)}.")
    elif sort == "wins":
        answer = f"{_possessive(name)} teams have beaten the {top['team_name']} the most: {int(top['w_all'])} times."
        analysis = [f"They're {rec(top)} in the regular season"
                    + (f" and {po_rec(top)} in the playoffs" if top["w_po"] + top["l_po"] else "") + "."]
    else:
        answer = (f"{_possessive(name)} {'worst' if sort == 'worst' else 'best'} record against any team is "
                  f"{rec(top)}, vs the {top['team_name']}.")
        analysis = [f"That's {_rate(top['win_pct'])}. Teams he's faced 20+ times."]
    total = "w_all" if sort == "wins" else "l_all"
    out = pool.head(int(params.get("limit", 10)))[["team_name", "gp", "w", "l", "win_pct", "w_po", "l_po", total]]
    out = out.rename(columns={"team_name": "opponent", "w_po": "playoff_w", "l_po": "playoff_l",
                              "l_all": "total_losses", "w_all": "total_wins"})
    return {"answer": answer, "analysis": analysis, "table": out.reset_index(drop=True),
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
        answer = (f"{player['full_name']} {_averaged(season)} {games['stl'].mean():.1f} steals, {games['blk'].mean():.1f} blocks "
                  f"and {games['dreb'].mean():.1f} defensive rebounds {'in his career' if career else _when(season)}.")
        analysis = [f"That's over {g:,} games."]
        mine = adv[adv["key"] == A.key(player["full_name"])] if len(adv) else adv
        if len(mine):
            if career:
                dws = mine["dws"].sum()
                rank = int((adv.groupby("key")["dws"].sum() > dws).sum()) + 1
                analysis.append(f"His {dws:.1f} defensive Win Shares are {_ordinal(rank)} all-time.")
            else:
                r = mine[mine["season"] == season]
                if len(r):
                    r = r.iloc[0]
                    analysis.append(f"Defensive Box Plus/Minus: {r['dbpm']:+.1f}. Defensive Win Shares: {r['dws']:.1f}"
                                    + (f", as of {asof}" if season == CURRENT_SEASON and asof else "") + ".")
        hon = honors_text(player["id"])
        if hon:
            analysis.append(f"Career honors: {hon}.")
        table = pd.DataFrame([{"stat": "Steals a game", "value": round(float(games["stl"].mean()), 1)},
                              {"stat": "Blocks a game", "value": round(float(games["blk"].mean()), 1)},
                              {"stat": "Defensive rebounds a game", "value": round(float(games["dreb"].mean()), 1)}])
        return {"answer": answer, "analysis": analysis, "table": table, "data": {}}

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
        answer = (f"The {name} are {o(t['drtg_rank'])} in defense this season, allowing {t['drtg']:.1f} points "
                  "per 100 possessions.")
        analysis = [f"They're {o(t['def_efg_rank'])} in opponent shooting, {o(t['def_tov_pct_rank'])} in forcing turnovers, "
                    f"{o(t['def_orb_pct_rank'])} on the defensive glass and {o(t['def_ft_rate_rank'])} in free throws allowed.",
                    "1st is the best defense."]
        table = pd.DataFrame([
            {"stat": "Points allowed per 100 possessions", "value": round(float(t["drtg"]), 1), "rank": int(t["drtg_rank"])},
            {"stat": "Opponent effective FG%", "value": f"{t['def_efg']:.1%}", "rank": int(t["def_efg_rank"])},
            {"stat": "Opponent turnover rate", "value": f"{t['def_tov_pct']:.1%}", "rank": int(t["def_tov_pct_rank"])},
            {"stat": "Opponent offensive rebounding", "value": f"{t['def_orb_pct']:.1%}", "rank": int(t["def_orb_pct_rank"])},
            {"stat": "Opponent free throws per shot", "value": f"{t['def_ft_rate']:.3f}", "rank": int(t["def_ft_rate_rank"])}])
        return {"answer": answer, "analysis": analysis, "table": table, "data": {}}
    if adv.empty:
        raise QueryError("Advanced stats aren't loaded (seed.py --advanced).")
    kind = params.get("kind", "season")
    limit = int(params.get("limit", 10))
    if kind == "all_time":
        car = adv.groupby(["key"]).agg(player=("player", "last"), dws=("dws", "sum"), g=("g", "sum")).reset_index()
        car = car.sort_values("dws", ascending=False).head(limit)
        top = car.iloc[0]
        answer = f"{top['player']} is the best defender ever by defensive Win Shares, with {top['dws']:.1f}."
        analysis = ["Win Shares, from Basketball-Reference, reward long careers on good defensive teams."]
        out = car[["player", "dws", "g"]].rename(columns={"player": "player_name"})
    else:
        season = params.get("season") or (CURRENT_SEASON if kind == "season" else None)
        pool = adv[adv["dbpm"].notna()]
        if season:
            pool = pool[(pool["season"] == season) & (pool["mp"] >= 500)]
            note = "Players with 500+ minutes" + (f", as of {asof}." if season == CURRENT_SEASON and asof else ".")
        else:
            pool = A.qualified(pool[pool["season"] != CURRENT_SEASON])
            note = "Qualified seasons since 1973-74."
        if pool.empty:
            raise QueryError("No defensive numbers for that season.")
        pool = pool.sort_values("dbpm", ascending=False).head(limit)
        top = pool.iloc[0]
        answer = (f"{top['player']} {'is' if season == CURRENT_SEASON else 'was'} the best defender {_when(season)} by "
                  f"defensive Box Plus/Minus, at {top['dbpm']:+.1f}." if season else
                  f"{_possessive(top['player'])} {top['season']} is the best defensive season by Box Plus/Minus, "
                  f"at {top['dbpm']:+.1f}.")
        analysis = [note]
        out = pool[["season", "player", "team", "g", "mp", "dbpm", "dws"]].rename(columns={"player": "player_name"})
    out.insert(0, "rank", range(1, len(out) + 1))
    return {"answer": answer, "analysis": analysis, "table": out.reset_index(drop=True), "data": {}}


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
            return {"answer": ready["answer"], "analysis": ready["analysis"], "table": pd.DataFrame(ready["table"]),
                    "data": {"trade": deal, "chart": ready["chart"]}}
        out = T.analyze(conn, deal)
    return {"answer": out["answer"], "analysis": out["analysis"], "table": out["table"],
            "data": {"trade": deal, "chart": out["chart"]}}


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
    lst = lambda items: _and(k for k, _ in items[:2])      # the headline names two; the ranks list them all
    ranked = lambda items: _and(f"{_ordinal(r)} in {k}" for k, r in items)
    good, bad = rep["strengths"], rep["weaknesses"]
    if good and bad:
        answer = f"The {nick} are best at {lst(good)}, and struggle with {lst(bad)}."
    elif good:
        answer = f"The {nick} are best at {lst(good)}, with no real weak spot."
    elif bad:
        answer = f"The {nick} struggle with {lst(bad)}, and aren't top six in anything."
    else:
        answer = f"The {nick} are in the middle of the league across the board."
    analysis = [f"They're {w}-{l}" + (f", and rank {ranked(good + bad)}" if good or bad else "") + "."]
    why = rep["why"]
    if why:
        # shooting decides most teams' games; anything else is worth saying so
        lead = "Like most teams, their" if why["key"] == "efg" else "Unlike most teams, their"
        analysis.append(f"{lead} games turn on {why['label']}: {TP.record_text(why)}.")
    with _connect() as conn:
        pv = TP.point_values(TP.game_factors(conn), team)
    if pv:
        order = sorted(pv["factors"].items(), key=lambda kv: -kv[1]["total"])
        analysis.append("In points a game against an average team: "
                        + _and(f"{TP.FACTOR_NAMES[k].lower()} {v['total']:+.1f}" for k, v in order) + ".")
    d = rep["distinct"]
    if d:
        analysis.append(f"{d['label'].capitalize()} {TP.verb(d['label'], 'matters', 'matter')} more for them "
                        f"than for most: {TP.record_text(d)}.")
    rows = []
    for b in rep["battles"]:
        rows.append({"battle": b["label"], "when_won": f"{b['won'][0]}-{b['won'][1]}",
                     "when_lost": f"{b['lost'][0]}-{b['lost'][1]}",
                     "win_pct_won": None if b["win_pct_won"] is None else round(b["win_pct_won"], 3),
                     "league": round(b["league_win_pct"], 3)})
    ranks = pd.DataFrame([{"area": k, "rank": r} for k, r in sorted(rep["ranks"].items(), key=lambda kv: kv[1])])
    return {"answer": answer, "analysis": analysis, "table": pd.DataFrame(rows),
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


def _team_fact(name):
    """engine/team_facts.py: one function a category, each given the database."""
    def handler(params):
        from engine import team_facts
        with _connect() as conn:
            return getattr(team_facts, name)(conn, params)
    return handler


HANDLERS = {
    **{name: _team_fact(name) for name in ("team_stat", "team_rank", "team_split", "team_streak", "team_game", "team_rare", "team_history", "playoff_runs", "franchise_leaders", "roster", "last_game",
                                           "ages", "player_record", "game_search", "playoff_averages", "playoff_leaders")},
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
    "without": without,
    "former_teams": former_teams,
    "season_wins": season_wins,
    "power_rankings": power_rankings,
    "award_race": award_race,
    "clutch": clutch,
    "expansion": expansion,
    "christmas": christmas,
    "series_recap": series_recap,
    "streak": streak,
    "recent_games": recent_games,
}


def follow_query(category, query, question=None):
    """Run the handler for an intent category on a dict of structured params.
    `question` is only used to log failures in the user's own words."""
    handler = HANDLERS.get(category)
    if handler is None:
        _log_failed(category, query, question)
        return {"category": category, "analysis": "", "table": None, "data": {}, "error": True,
                "answer": "Sorry, we're not capable of answering that."}
    try:
        result = handler(query or {})
    except QueryError as e:
        _log_failed(category, query, question, str(e))
        return {"category": category, "answer": plain_season(str(e)), "analysis": "", "table": None, "data": {},
                "error": True}
    # the analysis as one paragraph; no answer spells out the current season
    analysis = result.get("analysis") or []
    if isinstance(analysis, str):
        analysis = [analysis]
    tidy = lambda x: plain_season(x).replace("Jr..", "Jr.").replace("Sr..", "Sr.")
    return {"category": category, **result, "answer": tidy(result["answer"]),
            "analysis": " ".join(tidy(x) for x in analysis if x)}
