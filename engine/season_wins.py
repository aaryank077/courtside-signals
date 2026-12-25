"""How many games each team will win this season.

Every team is rated by its scoring margin so far, pulled toward what its last
season suggests (early margins are noisy). The games left on its real schedule
are then played out many times, with the ratings themselves uncertain: teams
get hurt, trade and improve. The amount each piece counts is measured from the
last SPAN finished seasons, and the whole method is replayed on them from the
same point in the season (backtest).

The page says how likely a win mark is in words, never as a percentage: it's a
read on a team, not odds.
"""

import math

import numpy as np
import pandas as pd

from engine.vocab import CURRENT_SEASON

MARKS = (55, 60, 65, 70)
SPAN = 20
SIMS = 4000
SEED = 7
DRIFT = 1.8             # points a game a team's strength moves by the season's end; set by the backtest
GAMES = 82
# chance of reaching a mark -> what the page says
WORDS = ((0.97, "Almost certain"), (0.80, "Very likely"), (0.60, "Likely"), (0.40, "Could go either way"),
         (0.20, "Unlikely"), (0.03, "Long shot"), (0.005, "Very long shot"), (0.0, "Out of reach"))


def word(p):
    return next(w for floor, w in WORDS if p >= floor)


def _label(year):
    return f"{year}-{str(year + 1)[-2:]}"


def fit(games):
    """What the past says: noise in one game, home edge, how much of last
    season's margin carries over and how far teams stray from that."""
    from engine import team_seasons as T
    cal = T.calibrate(games)
    net = T.season_table(games).set_index(["season", "team_id"])["net"]
    rows = []
    for (season, team), v in net.items():
        last = net.get((_label(int(season[:4]) - 1), team))
        if season in cal["seasons"] and last is not None:
            rows.append((last, v))
    x, y = np.array(rows).T
    carry = float((x * y).sum() / (x * x).sum())
    sampling = cal["noise"] ** 2 / GAMES
    spread = math.sqrt(max(float(((y - carry * x) ** 2).mean()) - sampling, 1.0))
    return {"noise": cal["noise"], "home": cal["home_edge"], "carry": carry, "spread": spread, "seasons": cal["seasons"]}


def rate(so_far, last_net, f):
    """{team id: (rating, how unsure)} from this season's games and last season's margin."""
    out = {}
    for team, g in so_far.groupby("team_id"):
        prior = f["carry"] * last_net.get(team, 0.0)
        info, prior_info = len(g) / f["noise"] ** 2, 1 / f["spread"] ** 2
        mean = (g["plus_minus"].mean() * info + prior * prior_info) / (info + prior_info)
        out[team] = (mean, math.sqrt(1 / (info + prior_info)))
    return out


def simulate(so_far, left, ratings, f, sims=SIMS, seed=SEED, drift=DRIFT):
    """{team id: array of final win totals}. left: rows of (home id, away id)."""
    rng = np.random.default_rng(seed)
    ids = sorted(ratings)
    at = {t: i for i, t in enumerate(ids)}
    mean = np.array([ratings[t][0] for t in ids])
    sd = np.array([math.hypot(ratings[t][1], drift) for t in ids])
    strength = rng.normal(mean, sd, (sims, len(ids)))
    wins = np.tile([(so_far[so_far["team_id"] == t]["wl"] == "W").sum() for t in ids], (sims, 1))
    home = np.array([at[h] for h, a in left], dtype=int)
    away = np.array([at[a] for h, a in left], dtype=int)
    if len(home):
        margin = strength[:, home] - strength[:, away] + f["home"] + rng.normal(0, f["noise"], (sims, len(home)))
        won = margin > 0
        for i in range(len(ids)):
            wins[:, i] += won[:, home == i].sum(axis=1) + (~won[:, away == i]).sum(axis=1)
    return {t: wins[:, i] for t, i in at.items()}


def _pairs(g):
    """(home id, away id) for each game in a team log."""
    h, a = g[g["matchup"].str.contains(" vs. ")], g[g["matchup"].str.contains(" @ ")]
    m = h.merge(a, on="game_id")
    return list(zip(m["team_id_x"], m["team_id_y"]))


def backtest(games, f, played, drift=DRIFT, sims=1500):
    """Replay each finished season from the day its teams had played about
    `played` games. One row per team and mark: the chance given, and whether it
    happened."""
    from engine import team_seasons as T
    net = T.season_table(games).set_index(["season", "team_id"])["net"]
    rows, totals = [], []
    for season in f["seasons"]:
        g = games[games["season"] == season].dropna(subset=["wl", "plus_minus"])
        if g.groupby("team_id").size().max() < GAMES - 1:
            continue                    # a shortened season has no 55 or 60 to reach
        n = g.sort_values("game_date").groupby("team_id").cumcount()
        days = sorted(g.loc[n[n == played - 1].index, "game_date"])
        day = days[len(days) // 2]
        so_far, rest = g[g["game_date"] <= day], g[g["game_date"] > day]
        last = {t: net.get((_label(int(season[:4]) - 1), t), 0.0) for t in g["team_id"].unique()}
        out = simulate(so_far, _pairs(rest), rate(so_far, last, f), f, sims=sims, drift=drift)
        final = g[g["wl"] == "W"].groupby("team_id").size()
        for t, w in out.items():
            lo, hi = np.percentile(w, [10, 90])
            totals.append((float(w.mean()), int(final.get(t, 0)), lo <= final.get(t, 0) <= hi))
            rows += [(season, t, m, float((w >= m).mean()), final.get(t, 0) >= m) for m in MARKS]
    return pd.DataFrame(rows, columns=["season", "team_id", "mark", "p", "hit"]), pd.DataFrame(totals, columns=["said", "won", "inside"])


def outlook(conn):
    """This season's teams, most expected wins first: [{team, name, w, l, wins,
    low, high, marks: {55: word, ...}}], with how the method did on past seasons."""
    from engine import champions
    from engine import team_seasons as T
    games = T.load(conn)
    if games.empty:
        return None
    so_far = games[(games["season"] == CURRENT_SEASON)].dropna(subset=["wl", "plus_minus"])
    if so_far.empty or so_far.groupby("team_id").size().min() < 10:
        return None                 # too early to say
    f = fit(games)
    try:
        sched = pd.read_sql("SELECT game_id, home_id, away_id, status FROM schedule WHERE substr(game_id, 1, 3) = '002'", conn)
    except pd.errors.DatabaseError:
        return None
    done = set(so_far["game_id"])
    left = [(int(r.home_id), int(r.away_id)) for r in sched.itertuples() if r.game_id not in done and r.home_id and r.away_id]
    net = T.season_table(games).set_index(["season", "team_id"])["net"]
    last = {t: net.get((_label(int(CURRENT_SEASON[:4]) - 1), t), 0.0) for t in so_far["team_id"].unique()}
    out = simulate(so_far, left, rate(so_far, last, f), f)
    names = champions.team_names(conn)
    teams = []
    for t, w in out.items():
        g = so_far[so_far["team_id"] == t]
        abbr = g["team"].iloc[-1]
        lo, hi = np.percentile(w, [10, 90])
        teams.append({"team": abbr, "name": champions.team_name(names, abbr, CURRENT_SEASON), "w": int((g["wl"] == "W").sum()),
                      "l": int((g["wl"] == "L").sum()), "wins": round(float(w.mean())), "mean": float(w.mean()), "low": int(lo), "high": int(hi),
                      "marks": {str(m): word(float((w >= m).mean())) for m in MARKS}})
    teams.sort(key=lambda t: (-t.pop("mean"), t["team"]))
    played = int(so_far.groupby("team_id").size().median())
    test, totals = backtest(games, f, played)
    return {"teams": teams, "marks": list(MARKS), "as_of": str(so_far["game_date"].max())[:10],
            "check": {"seasons": int(test["season"].nunique()), "off": round(float((totals["said"] - totals["won"]).abs().mean()), 1),
                      "inside": f"{round(10 * totals['inside'].mean())} in 10", "played": played},
            "method": [
                {"title": "Rate each team", "text": "By its average scoring margin so far, pulled toward what last season suggests, since early margins are noisy."},
                {"title": "Play out the schedule", "text": f"The games it has left, home and away, {SIMS:,} times. Its rating can also move, as injuries and trades move real teams."},
                {"title": "Check it", "text": f"Replayed from this point in {int(test['season'].nunique())} past seasons, its win totals were off by {float((totals['said'] - totals['won']).abs().mean()):.0f} on average. "
                                              f"The range shown held about {round(10 * totals['inside'].mean())} times in 10."},
                {"title": "Words, not odds", "text": "How likely a mark is comes in words on purpose. This is a read on a team, not something to bet on."}]}

