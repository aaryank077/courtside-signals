"""Team seasons: every team's game results since 1946-47, and a model of how
often extreme seasons (82-0, 74+ wins, 0-82) should happen.

The model:

1. A team's strength is its average scoring margin for the season (net
   points per game). A game's margin is the home team's net minus the road
   team's, plus home-court advantage, plus noise. The home edge and the size
   of the noise are measured from recent seasons' actual games.
2. How spread out teams are is measured from recent seasons too: the standard
   deviation of team net ratings (a tighter league means fewer extreme teams).
3. A simulated season draws 30 team strengths from that spread and plays a
   schedule of 82 games each. For outcomes too rare to ever show up in a
   simulation (82-0), each team's chance is computed exactly: the product of
   its chance of winning every game on its schedule.
4. Before trusting it, the model is checked against history: how many 65+ and
   70+ win seasons it expects over the recent era vs how many there were.
"""

import math
import sqlite3
import time

import numpy as np
import pandas as pd

from engine.fetch import with_retries
from engine.vocab import CURRENT_SEASON

TEAMS = 30
GAMES = 82
RECENT = 20            # seasons used for the league's spread, home edge and noise
SEED = 11

CREATE = ("CREATE TABLE IF NOT EXISTS team_games (season TEXT, game_id TEXT, game_date TEXT, "
          "team_id INTEGER, team TEXT, matchup TEXT, wl TEXT, pts REAL, plus_minus REAL)")


def _seasons():
    first = 1946
    return [f"{y}-{str(y + 1)[-2:]}" for y in range(first, int(CURRENT_SEASON[:4]) + 1)]


def _commit(conn, tries=10):
    for attempt in range(tries):
        try:
            return conn.commit()
        except sqlite3.OperationalError as e:
            if "locked" not in str(e) or attempt == tries - 1:
                raise
            time.sleep(5 * (attempt + 1))


def store_season(conn, season, df):
    """Replace one season's team games with a league-wide team game log."""
    conn.execute(CREATE)
    df = df.rename(columns=str.lower).rename(columns={"team_abbreviation": "team"})
    df["season"] = season
    df["game_date"] = pd.to_datetime(df["game_date"]).dt.strftime("%Y-%m-%d")
    df = df[["season", "game_id", "game_date", "team_id", "team", "matchup", "wl", "pts", "plus_minus"]]
    conn.execute("DELETE FROM team_games WHERE season = ?", (season,))
    df.to_sql("team_games", conn, if_exists="append", index=False)
    _commit(conn)


def fetch(conn, pause=0.6, progress=print):
    """Store every season's team game log; past seasons once, the current one each run."""
    from nba_api.stats.endpoints import leaguegamelog
    conn.execute(CREATE)
    have = {r[0] for r in conn.execute("SELECT DISTINCT season FROM team_games")}
    todo = [s for s in _seasons() if s not in have or s == CURRENT_SEASON]
    progress(f"  fetching team game logs for {len(todo)} seasons...")
    for season in todo:
        df = with_retries(lambda: leaguegamelog.LeagueGameLog(
            season=season, player_or_team_abbreviation="T",
            season_type_all_star="Regular Season", timeout=60).get_data_frames()[0],
            f"{season} team game log")
        if df is None or df.empty:
            continue
        store_season(conn, season, df)
        progress(f"    {season}: {len(df) // 2} games")
        time.sleep(pause)


def load(conn):
    """Every team game (cached until the table changes)."""
    from engine.frames import cached
    return cached(conn, "team_games", ["team_games"], lambda: _load(conn))


def seasons(conn):
    """season_table(load(conn)), cached the same way."""
    from engine.frames import cached
    return cached(conn, "team_seasons", ["team_games"], lambda: season_table(_load(conn)))


def _load(conn):
    from engine.frames import read_table
    try:
        return read_table(conn, "team_games")
    except Exception:
        return pd.DataFrame()


def season_table(games):
    """One row per team-season: games, wins, losses, net (average margin)."""
    g = games.dropna(subset=["wl"]).assign(win=lambda d: (d["wl"] == "W").astype(int))
    out = g.groupby(["season", "team_id"]).agg(
        team=("team", "last"), games=("wl", "size"),
        wins=("win", "sum"), net=("plus_minus", "mean")).reset_index()
    out["losses"] = out["games"] - out["wins"]
    out["pct"] = out["wins"] / out["games"]
    return out


def _full(table):
    """Completed seasons only."""
    return table[table["season"] != CURRENT_SEASON]


def calibrate(games):
    """Home edge, per-game noise and team spread from the last RECENT full seasons."""
    table = _full(season_table(games))
    recent = sorted(table["season"].unique())[-RECENT:]
    t = table[table["season"].isin(recent)]
    net = t.set_index(["season", "team_id"])["net"]
    g = games[games["season"].isin(recent)].dropna(subset=["plus_minus"]).copy()
    g["home"] = g["matchup"].str.contains(" vs. ")
    home = g[g["home"]][["season", "game_id", "team_id", "plus_minus"]]
    road = g[~g["home"]][["season", "game_id", "team_id"]].rename(columns={"team_id": "opp_id"})
    m = home.merge(road, on=["season", "game_id"])
    m["h_net"] = net.reindex(list(zip(m["season"], m["team_id"]))).to_numpy()
    m["r_net"] = net.reindex(list(zip(m["season"], m["opp_id"]))).to_numpy()
    m = m.dropna()
    # nets already include the home/road split of each team's schedule (balanced),
    # so the home edge is the average home margin beyond the strength gap
    gap = m["h_net"] - m["r_net"]
    home_edge = float((m["plus_minus"] - gap).mean())
    noise = float((m["plus_minus"] - gap - home_edge).std())
    observed = float(t["net"].std())
    # a season's net is itself noisy (luck over 82 games); the true spread of
    # team strength is what's left after taking that out
    spread = math.sqrt(max(observed ** 2 - noise ** 2 / GAMES, 0.25))
    return {"home_edge": home_edge, "noise": noise, "spread": spread, "observed_spread": observed,
            "seasons": recent, "games": len(m)}


def _schedule(rng, n_seasons):
    """Opponent index and home flag for each team's 82 games (random balanced-ish schedule)."""
    opp = np.empty((n_seasons, TEAMS, GAMES), dtype=np.int16)
    for t in range(TEAMS):
        others = np.array([o for o in range(TEAMS) if o != t])
        opp[:, t, :] = others[rng.integers(0, TEAMS - 1, (n_seasons, GAMES))]
    home = np.zeros((n_seasons, TEAMS, GAMES), dtype=bool)
    home[:, :, : GAMES // 2] = True
    return opp, home


def _log_erfc(z):
    """log erfc(z) for z >= 0 (Numerical Recipes erfcc; ~1e-7 relative error, so
    it stays accurate deep in the tail, where 82-0 lives)."""
    t = 1.0 / (1.0 + 0.5 * z)
    poly = (-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
            t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
            t * (-0.82215223 + t * 0.17087277)))))))))
    return np.log(t) + poly


def _log_norm_cdf(x):
    """log P(N(0,1) < x), accurate in both tails."""
    x = np.asarray(x, dtype=float)
    z = np.abs(x) / math.sqrt(2)
    log_tail = math.log(0.5) + _log_erfc(z)          # log P(N < -|x|)
    return np.where(x < 0, log_tail, np.log1p(-np.exp(log_tail)))


def _norm_cdf(x):
    return np.exp(_log_norm_cdf(x))


def simulate(cal, n_seasons=40000, seed=SEED, chunk=4000):
    """Per-season chances of extreme records, plus the simulated win distribution."""
    rng = np.random.default_rng(seed)
    max_wins, min_wins, wins_hist = [], [], np.zeros(GAMES + 1)
    log_none_perfect, log_none_winless = [], []
    for start in range(0, n_seasons, chunk):
        n = min(chunk, n_seasons - start)
        nets = rng.normal(0, cal["spread"], (n, TEAMS))
        nets -= nets.mean(axis=1, keepdims=True)
        opp, home = _schedule(rng, n)
        mine = np.repeat(nets[:, :, None], GAMES, axis=2)
        theirs = np.take_along_axis(np.repeat(nets[:, None, :], TEAMS, axis=1), opp.astype(np.int64), axis=2)
        edge = np.where(home, cal["home_edge"], -cal["home_edge"])
        z = (mine - theirs + edge) / cal["noise"]
        # exact chance of winning (or losing) every game, per team
        lp_all = _log_norm_cdf(z).sum(axis=2)
        lp_none = _log_norm_cdf(-z).sum(axis=2)
        log_none_perfect.append(np.log1p(-np.minimum(np.exp(lp_all), 1 - 1e-15)).sum(axis=1))
        log_none_winless.append(np.log1p(-np.minimum(np.exp(lp_none), 1 - 1e-15)).sum(axis=1))
        # play the games for the win distribution
        wins = (rng.random(z.shape) < _norm_cdf(z)).sum(axis=2)
        max_wins.append(wins.max(axis=1))
        min_wins.append(wins.min(axis=1))
        wins_hist += np.bincount(wins.ravel(), minlength=GAMES + 1)
    max_wins, min_wins = np.concatenate(max_wins), np.concatenate(min_wins)
    p_perfect = float(np.mean(-np.expm1(np.concatenate(log_none_perfect))))
    p_winless = float(np.mean(-np.expm1(np.concatenate(log_none_winless))))
    return {"max_wins": max_wins, "min_wins": min_wins, "wins_hist": wins_hist / wins_hist.sum(),
            "p_perfect": p_perfect, "p_winless": p_winless, "n": n_seasons}


def years_to(p_season):
    """Median years until something with this per-season chance first happens."""
    if p_season <= 0:
        return math.inf
    return math.log(0.5) / math.log1p(-p_season)


def chance_within(p_season, years):
    return 1 - (1 - p_season) ** years


def check(cal, sim, table):
    """History vs model over the calibration seasons: 65+ and 70+ win teams, and
    teams at 15 wins or fewer (82-game seasons only)."""
    t = _full(table)
    t = t[t["season"].isin(cal["seasons"]) & (t["games"] == GAMES)]
    n_seasons = t["season"].nunique()
    rows = []
    for label, fn_hist, p_team in [
        ("65+ wins", lambda d: (d["wins"] >= 65).sum(), sim["wins_hist"][65:].sum()),
        ("70+ wins", lambda d: (d["wins"] >= 70).sum(), sim["wins_hist"][70:].sum()),
        ("15 or fewer wins", lambda d: (d["wins"] <= 15).sum(), sim["wins_hist"][:16].sum()),
    ]:
        rows.append({"what": label, "seasons": n_seasons, "actual": int(fn_hist(t)),
                     "model": round(float(p_team * TEAMS * n_seasons), 1)})
    return rows
