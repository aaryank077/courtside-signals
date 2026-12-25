"""League-wide game history: how common a stat line is, now and in other eras.

Data (nba_api LeagueGameLog, one call per season for players and one for teams):
- league_games: every player-game since 1946-47 with a notable line (25+ pts,
  15+ reb, 10+ ast, 5+ stl, 5+ blk or 6+ threes). Every "big game" question
  has at least one number that high, so the smaller games aren't needed to
  count matches; keeping only these keeps the table small.
- league_seasons: per season, the number of player-games and team-games,
  league averages per team-game (pts, reb, ast, fg3m, ...) for era scaling,
  and the share of player-games with each stat recorded (rebounds and
  assists are patchy before about 1960; steals and blocks start in 1973-74,
  threes in 1979-80).

The full backfill (about 80 seasons, a few minutes) runs from
`seed.py --history`; questions refresh the current season once a day.
"""

from datetime import date

import pandas as pd

from engine.fetch import _last_refresh, _mark_refreshed, _say, offline, with_retries
from engine.vocab import CURRENT_SEASON

FIRST_SEASON = 1946
STATS = ["pts", "reb", "ast", "stl", "blk", "fg3m"]
NOTABLE = {"pts": 25, "reb": 15, "ast": 10, "stl": 5, "blk": 5, "fg3m": 6}
STAT_WORDS = {"pts": "points", "reb": "rebounds", "ast": "assists", "stl": "steals",
              "blk": "blocks", "fg3m": "threes"}
TEXT_COLS = ["season", "game_id", "game_date", "player_name", "team", "matchup", "wl"]
NUM_COLS = ["player_id", "min", "pts", "reb", "ast", "stl", "blk", "fg3m",
            "fgm", "fga", "ftm", "fta", "tov"]
KEEP_COLS = TEXT_COLS[:3] + ["player_id"] + TEXT_COLS[3:] + NUM_COLS[1:]

# explicit types: early seasons have no rebounds at all, and letting pandas
# create the table from them would make those columns TEXT
CREATE_GAMES = ("CREATE TABLE IF NOT EXISTS league_games ("
                + ", ".join([f"{c} TEXT" for c in TEXT_COLS] + [f"{c} REAL" for c in NUM_COLS])
                + ")")
SUMMARY_NUM = (["player_games", "team_games"]
               + [f"team_{s}" for s in STATS + ["fga", "fta", "oreb", "tov"]]
               + [f"coverage_{s}" for s in STATS])
CREATE_SEASONS = ("CREATE TABLE IF NOT EXISTS league_seasons (season TEXT, "
                  + ", ".join(f"{c} REAL" for c in SUMMARY_NUM) + ")")


def season_label(start):
    return f"{start}-{str(start + 1)[-2:]}"


def all_seasons():
    return [season_label(y) for y in range(FIRST_SEASON, int(CURRENT_SEASON[:4]) + 1)]


# ---------------------------------------------------------------- fetching

def fetch_season(season):
    """(notable player-games, season summary row) for one season, or (None, None)."""
    from nba_api.stats.endpoints import leaguegamelog

    def get(kind):
        return with_retries(lambda: leaguegamelog.LeagueGameLog(
            season=season, player_or_team_abbreviation=kind,
            season_type_all_star="Regular Season", timeout=60).get_data_frames()[0],
            f"{season} {kind} game log")

    players, teams = get("P"), get("T")
    if players is None or teams is None:
        return None, None
    return summarize(season, players, teams)


def summarize(season, players, teams):
    """(notable player-games, season summary row) from a season's player and
    team game logs."""
    players = players.rename(columns=str.lower).rename(columns={"team_abbreviation": "team"})
    teams = teams.rename(columns=str.lower)

    summary = {"season": season, "player_games": len(players), "team_games": len(teams)}
    for stat in STATS + ["fga", "fta", "oreb", "tov"]:
        col = teams[stat] if stat in teams else pd.Series(dtype=float)
        summary[f"team_{stat}"] = float(col.mean()) if col.notna().any() else None
    for stat in STATS:
        summary[f"coverage_{stat}"] = float(players[stat].notna().mean()) if stat in players else 0.0

    mask = pd.Series(False, index=players.index)
    for stat, minimum in NOTABLE.items():
        if stat in players:
            mask |= players[stat].fillna(0) >= minimum
    notable = players[mask].assign(season=season)
    notable["game_date"] = pd.to_datetime(notable["game_date"]).dt.strftime("%Y-%m-%d")
    for col in KEEP_COLS:
        if col not in notable:
            notable[col] = None
    notable = notable[KEEP_COLS]
    for col in NUM_COLS:
        notable[col] = pd.to_numeric(notable[col], errors="coerce")
    return notable, summary


def store_season(conn, notable, summary):
    season = summary["season"]
    conn.execute(CREATE_GAMES)
    conn.execute(CREATE_SEASONS)
    for table in ("league_games", "league_seasons"):
        conn.execute(f"DELETE FROM {table} WHERE season = ?", (season,))
    if not notable.empty:
        notable.to_sql("league_games", conn, if_exists="append", index=False)
    pd.DataFrame([summary]).to_sql("league_seasons", conn, if_exists="append", index=False)
    conn.commit()


def ensure_season(conn, season):
    """Past seasons are fetched once; the current season at most once a day."""
    key = f"history:{season}"
    last = _last_refresh(conn, key)
    if offline() or (last and (season != CURRENT_SEASON or last == date.today().isoformat())):
        return False
    notable, summary = fetch_season(season)
    if summary is None:
        _say(f"Couldn't fetch the {season} league game log; using what's stored.")
        return False
    store_season(conn, notable, summary)
    _mark_refreshed(conn, key)
    return True


def backfill(conn, seasons=None, pause=0.6):
    """Fetch every season not stored yet. Returns how many were fetched."""
    import time
    fetched = 0
    for season in seasons or all_seasons():
        if ensure_season(conn, season):
            fetched += 1
            _say(f"  {season}")
            time.sleep(pause)
    return fetched


# ---------------------------------------------------------------- analysis

def load(conn):
    """(notable games, league seasons), cached until either table changes."""
    from engine.frames import cached
    return cached(conn, "league_history", ["league_games", "league_seasons"], lambda: _load(conn))


def _load(conn):
    from engine.frames import read_table
    try:
        games = read_table(conn, "league_games")
        seasons = pd.read_sql("SELECT * FROM league_seasons", conn)
    except Exception:
        return pd.DataFrame(), pd.DataFrame()
    for col in NUM_COLS:
        games[col] = pd.to_numeric(games[col], errors="coerce")
    for col in SUMMARY_NUM:
        seasons[col] = pd.to_numeric(seasons[col], errors="coerce")
    return games, seasons.sort_values("season").reset_index(drop=True)


def matches(games, line):
    mask = pd.Series(True, index=games.index)
    for stat, minimum in line.items():
        mask &= games[stat].fillna(-1) >= minimum
    return games[mask]


def covered(seasons, line, threshold=0.9):
    """Seasons where every stat in the line was recorded for most games."""
    ok = pd.Series(True, index=seasons.index)
    for stat in line:
        ok &= seasons[f"coverage_{stat}"].fillna(0) >= threshold
    return seasons[ok]


def line_text(line):
    parts = [f"{v} {STAT_WORDS.get(k, k)}" for k, v in line.items()]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def scale(line, seasons, from_season, to_seasons):
    """The line scaled by league per-team-game averages: what the same share
    of league production would be in `to_seasons` (averaged)."""
    base = seasons.set_index("season")
    out = {}
    for stat, value in line.items():
        now = base.at[from_season, f"team_{stat}"] if from_season in base.index else None
        then = base.loc[base.index.isin(to_seasons), f"team_{stat}"].dropna()
        if not now or then.empty:
            continue
        out[stat] = round(value * then.mean() / now)
    return out


def decade_table(games, seasons, line, now_season):
    """Per decade: matching games, the share of player-games whose box score has
    every stat in the line, the rate per 10,000 of those player-games, the line
    scaled to that decade's league averages, and how many games met it.

    Every season where the stats were tracked at all is counted, so the games
    column adds up to the all-time total in the answer; early decades with
    patchy box scores say so in the box_scores column instead of being dropped.
    """
    cov = seasons[[f"coverage_{s}" for s in line]].fillna(0).min(axis=1)
    seasons = seasons.assign(_cov=cov)[cov >= 0.05]   # a handful of box scores isn't a decade
    rows = []
    for decade, group in seasons.groupby(seasons["season"].str[:3]):
        names = group["season"].tolist()
        in_decade = games[games["season"].isin(names)]
        hits = matches(in_decade, line)
        recorded = (group["player_games"] * group["_cov"]).sum()
        eq = scale(line, seasons, now_season, names)
        eq_hits = matches(in_decade, eq) if len(eq) == len(line) else pd.DataFrame()
        rows.append({"decade": f"{decade}0s", "seasons": len(names),
                     "games": len(hits),
                     "box_scores": f"{recorded / group['player_games'].sum():.0%}",
                     "per_10k_player_games": _sig(10000 * len(hits) / recorded) if recorded else 0.0,
                     "equivalent": line_text(eq) if len(eq) == len(line) else "n/a",
                     "games_meeting_equivalent": len(eq_hits) if len(eq) == len(line) else None})
    return pd.DataFrame(rows)


def _sig(x):
    """Two significant figures, so 0.03 and 0.04 don't both round to 0.0."""
    if x == 0:
        return 0.0
    from math import floor, log10
    return round(x, max(1, 1 - floor(log10(abs(x)))))


FULL_SEASON_TEAM_GAMES = 30 * 82   # every team's games in a full season today


def poisson_range(k, level=0.9):
    """Two-sided interval for a Poisson mean after seeing k events (exact, by
    bisection on the CDF): with 3 games so far, the true rate could be 0.8 to 7.8."""
    from math import exp, lgamma, log

    def cdf(n, lam):        # P(X <= n)
        if n < 0:
            return 0.0
        if lam == 0:
            return 1.0
        return sum(exp(i * log(lam) - lam - lgamma(i + 1)) for i in range(n + 1))

    def solve(f, target):   # f decreasing in lam
        lo, hi = 0.0, 10.0 * k + 20
        for _ in range(80):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) > target else (lo, mid)
        return (lo + hi) / 2

    a = (1 - level) / 2
    low = 0.0 if k == 0 else solve(lambda lam: cdf(k - 1, lam), 1 - a)
    high = solve(lambda lam: cdf(k, lam), a)
    return low, high


def season_rates(games, seasons, line):
    """Per season: games meeting the line, the rate scaled to a full season at
    today's league size (so 1950s seasons with 9 teams compare fairly), whether
    the stats were recorded, and who had the most such games."""
    hits = matches(games, line)
    recorded = set(covered(seasons, line)["season"])
    by_season = dict(tuple(hits.groupby("season")))
    rows = []
    for _, sea in seasons.iterrows():
        mine = by_season.get(sea["season"], hits.iloc[:0])
        top = mine["player_name"].value_counts()
        team_games = sea["team_games"] or 0
        rows.append({"season": sea["season"], "games": len(mine),
                     "rate": round(len(mine) * FULL_SEASON_TEAM_GAMES / team_games, 1)
                             if team_games else 0.0,
                     "recorded": sea["season"] in recorded,
                     "tracked": all((sea[f"coverage_{st}"] or 0) > 0 for st in line),
                     "team_games": int(team_games),
                     "leader": top.index[0] if len(top) else "",
                     "leader_games": int(top.iloc[0]) if len(top) else 0})
    return rows
