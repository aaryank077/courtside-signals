"""New teams and moved teams: how they did in their first years.

Which franchises were added to the league, and which moved to another city, is
typed in (box scores can't say). Everything else is read from team_games,
playoff_games and champions, by the NBA's team ids, so a franchise is followed
through its names.

Left out: the four teams that came from the ABA in 1976 (already going
concerns), and moves inside one metro area (the Nets to Brooklyn, the Bullets
to Landover, the Warriors to Oakland).
"""

import pandas as pd

from engine.vocab import CURRENT_SEASON

YEARS = 5

EXPANSION = [   # (team id, first season's start year, name then)
    (1610612764, 1961, "Chicago Packers"), (1610612741, 1966, "Chicago Bulls"),
    (1610612760, 1967, "Seattle SuperSonics"), (1610612745, 1967, "San Diego Rockets"),
    (1610612756, 1968, "Phoenix Suns"), (1610612749, 1968, "Milwaukee Bucks"),
    (1610612757, 1970, "Portland Trail Blazers"), (1610612746, 1970, "Buffalo Braves"),
    (1610612739, 1970, "Cleveland Cavaliers"), (1610612762, 1974, "New Orleans Jazz"),
    (1610612742, 1980, "Dallas Mavericks"), (1610612766, 1988, "Charlotte Hornets"),
    (1610612748, 1988, "Miami Heat"), (1610612753, 1989, "Orlando Magic"),
    (1610612750, 1989, "Minnesota Timberwolves"), (1610612761, 1995, "Toronto Raptors"),
    (1610612763, 1995, "Vancouver Grizzlies"), (1610612766, 2004, "Charlotte Bobcats"),
]
RELOCATED = [   # (team id, first season in the new city, name there, city it left)
    (1610612737, 1951, "Milwaukee Hawks", "Tri-Cities"), (1610612737, 1955, "St. Louis Hawks", "Milwaukee"),
    (1610612765, 1957, "Detroit Pistons", "Fort Wayne"), (1610612758, 1957, "Cincinnati Royals", "Rochester"),
    (1610612747, 1960, "Los Angeles Lakers", "Minneapolis"),
    (1610612744, 1962, "San Francisco Warriors", "Philadelphia"),
    (1610612755, 1963, "Philadelphia 76ers", "Syracuse"), (1610612764, 1963, "Baltimore Bullets", "Chicago"),
    (1610612737, 1968, "Atlanta Hawks", "St. Louis"), (1610612745, 1971, "Houston Rockets", "San Diego"),
    (1610612758, 1972, "Kansas City-Omaha Kings", "Cincinnati"),
    (1610612746, 1978, "San Diego Clippers", "Buffalo"), (1610612762, 1979, "Utah Jazz", "New Orleans"),
    (1610612746, 1984, "Los Angeles Clippers", "San Diego"),
    (1610612758, 1985, "Sacramento Kings", "Kansas City"), (1610612763, 2001, "Memphis Grizzlies", "Vancouver"),
    (1610612740, 2002, "New Orleans Hornets", "Charlotte"), (1610612760, 2008, "Oklahoma City Thunder", "Seattle"),
]
# the league files the first Charlotte Hornets' seasons under today's Charlotte
# team, so the season before their move is found there
BEFORE_ID = {(1610612740, 2002): 1610612766}


def label(year):
    return f"{year}-{str(year + 1)[-2:]}"


def _playoffs(conn):
    """{(team abbreviation, season)} of every playoff team."""
    try:
        rows = conn.execute("SELECT DISTINCT substr(matchup, 1, 3), season_id FROM playoff_games").fetchall()
    except Exception:
        return set()
    return {(t, label(int(str(s)[1:]))) for t, s in rows}


def _table(conn, entries):
    """One row per franchise start: its record in each of the first YEARS
    seasons, the season before (moves), and when it first won more than it
    lost, made the playoffs and won a title. Seasons still going don't count."""
    from engine import team_seasons as T
    if T.load(conn).empty:
        return pd.DataFrame()
    seasons = T.seasons(conn)
    seasons = seasons[seasons["season"] != CURRENT_SEASON]
    playoffs = _playoffs(conn)
    try:
        champs = set(conn.execute("SELECT team, season FROM champions").fetchall())
    except Exception:
        champs = set()
    rows = []
    for team_id, year, name, *old in entries:
        mine = seasons[(seasons["team_id"] == team_id) & (seasons["season"] >= label(year))].sort_values("season")
        if mine.empty or mine["season"].iloc[0] != label(year):
            continue
        keys = list(zip(mine["team"], mine["season"]))
        nth = lambda hit: next((int(s[:4]) - year + 1 for (t, s), ok in zip(keys, hit) if ok), None)
        row = {"team": name, "season": label(year), "w": int(mine["wins"].iloc[0]), "l": int(mine["losses"].iloc[0]),
               "win_pct": round(float(mine["pct"].iloc[0]), 3),
               "winning": nth(list(mine["wins"] > mine["losses"])),
               "playoffs": nth([k in playoffs for k in keys]), "title": nth([k in champs for k in keys])}
        for n in range(YEARS):
            got = mine[mine["season"] == label(year + n)]
            row[f"y{n + 1}"] = float(got["pct"].iloc[0]) if len(got) else None
        if old:
            row["left"] = old[0]
            prev = seasons[(seasons["team_id"] == BEFORE_ID.get((team_id, year), team_id))
                           & (seasons["season"] == label(year - 1))]
            row["before"] = float(prev["pct"].iloc[0]) if len(prev) else None
        rows.append(row)
    return pd.DataFrame(rows)


def expansion(conn):
    return _table(conn, EXPANSION)


def relocated(conn):
    return _table(conn, RELOCATED)


def by_year(table):
    """Average win percentage in each of the first YEARS seasons."""
    return [float(table[f"y{n + 1}"].mean()) for n in range(YEARS)]


def typical(values):
    v = sorted(x for x in values if x == x and x is not None)
    return int(v[len(v) // 2]) if v else None
