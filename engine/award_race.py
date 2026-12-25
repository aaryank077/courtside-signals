"""Our own MVP and Defensive Player of the Year rankings.

Learned from who actually won: a model of the choice voters made each season
(a conditional logit) from what every candidate had done, compared with the
league that year. It uses box-score numbers, the team's record or defense, how
many games he's played, for MVP how good his best teammate is (carrying a team
helps), and two ratings of our own:

    impact, defense   estimates of Basketball-Reference's box plus-minus and its
                      defensive half, fitted to it from box scores, so they can be
                      worked out the morning after a game (its own numbers can't)

Everything is recomputed daily, and again as of a week ago for the movement.
The method is tested by hiding each past season in turn and ranking it as of
today's date. The page shows points, never odds: 100 is what the average past winner had
at this point of his season, and 0 is an average regular.
"""

import numpy as np
import pandas as pd

from engine.vocab import CURRENT_SEASON

STATS = ["min", "fgm", "fga", "fg3m", "ftm", "fta", "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf", "pts"]
FIRST = 1983            # both awards, with every stat recorded
MAX_MISSED = 17         # 65 games needed for the award, since 2023-24
SHOWN = 10
CLUTCH_SEASONS = 12     # past seasons of clutch numbers needed before asking whether voters care
AWARDS = {
    "mvp": {"name": "MVP", "uses": ["pts_pg", "reb_pg", "ast_pg", "rts", "wp", "part", "impact", "help"]},
    "dpoy": {"name": "Defensive Player of the Year", "uses": ["blk_pg", "stl_pg", "dreb_pg", "team_d", "wp", "part", "mpg", "defense"]},
}
MONTHS = "CASE substr(game_date, 1, 3) " + " ".join(
    f"WHEN '{m}' THEN {i}" for i, m in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), 1)) + " END"
DAY = f"(CAST(substr(game_date, 9, 4) AS INTEGER) * 10000 + {MONTHS} * 100 + CAST(substr(game_date, 5, 2) AS INTEGER))"


def _label(year):
    return f"{year}-{str(year + 1)[-2:]}"


# ---------------------------------------------------------------- what each player has done

def table(conn, first, last, day=None):
    """One row per player-season from `first` to `last`. day: only games up to
    this month and day of each season ("12-23")."""
    where, args = "season_id >= ? AND season_id <= ?", [f"2{first}", f"2{last}"]
    if day:
        m, d = map(int, day.split("-"))
        later = 0 if m >= 9 else 1                  # January to June is the season's second year
        where += f" AND {DAY} <= (CAST(substr(season_id, 2) AS INTEGER) + {later}) * 10000 + {m * 100 + d}"
    sums = ", ".join(f"SUM({s}) AS {s}" for s in STATS)
    # with MAX(), SQLite takes the other columns from that row: his latest team
    p = pd.read_sql(f"SELECT CAST(substr(season_id, 2) AS INTEGER) AS y, player_id, player_name AS name, substr(matchup, 1, 3) AS team, "
                    f"COUNT(*) AS gp, {sums}, MAX({DAY}) AS last_day FROM games WHERE {where} GROUP BY season_id, player_id", conn, params=args)
    side = lambda cut: pd.read_sql(f"SELECT CAST(substr(season_id, 2) AS INTEGER) AS y, {cut} AS team, COUNT(DISTINCT game_id) AS tg, "
                                   f"COUNT(DISTINCT CASE WHEN wl = 'W' THEN game_id END) AS tw, {sums} FROM games WHERE {where} "
                                   f"GROUP BY season_id, team", conn, params=args)
    t = side("substr(matchup, 1, 3)").merge(side("substr(matchup, -3)"), on=["y", "team"], suffixes=("", "_o"))
    used = lambda x: t[f"fga{x}"] + 0.44 * t[f"fta{x}"] - t[f"oreb{x}"] + t[f"tov{x}"]
    t["poss"] = (used("") + used("_o")) / 2
    t["wp"] = t["tw"] / t["tg"]
    for col, pts in (("off", "pts"), ("team_d", "pts_o")):
        rate = 100 * t[pts] / t["poss"]
        t[col] = rate - rate.groupby(t["y"]).transform("mean")
    t["net"], t["team_d"] = t["off"] - t["team_d"], -t["team_d"]          # bigger is better for both
    p = p.merge(t[["y", "team", "tg", "tw", "wp", "net", "team_d", "poss", "min"]].rename(columns={"min": "team_min"}), on=["y", "team"])
    on = (p["min"] / (p["team_min"] / 5) * p["poss"]).clip(lower=1)
    for s in STATS[1:]:
        p[f"r_{s}"] = 100 * p[s] / on
    shots = p["fga"] + 0.44 * p["fta"]
    lg = p.groupby("y")[["pts", "fga", "fta"]].transform("sum")
    p["rts"] = p["pts"] / (2 * shots).clip(lower=1) - lg["pts"] / (2 * (lg["fga"] + 0.44 * lg["fta"]))
    p["usg"] = p["r_fga"] + 0.44 * p["r_fta"] + p["r_tov"]
    for s in ("pts", "reb", "ast", "stl", "blk", "dreb"):
        p[f"{s}_pg"] = p[s] / p["gp"]
    p["mpg"], p["part"] = p["min"] / p["gp"], (p["gp"] / p["tg"]).clip(upper=1)
    return p


# ---------------------------------------------------------------- our ratings

def _inputs(p):
    cols = ["r_pts", "r_ast", "r_oreb", "r_dreb", "r_stl", "r_blk", "r_tov", "r_pf", "r_fg3m", "usg", "rts", "net", "mpg"]
    more = [p["usg"] * p["rts"], p["r_ast"] ** 2, p["r_ast"] * p["r_reb"], p["r_pts"] * p["rts"], p["r_blk"] * p["r_dreb"]]
    return np.column_stack([p[cols].to_numpy(float), *more])


def fit_ratings(conn, p):
    """Weights that turn box scores into BPM and its defensive half, from
    every finished season's regulars. Returns rate(players) -> (impact, defense)."""
    from engine.advanced import key
    adv = pd.read_sql("SELECT season, key, mp, bpm, dbpm FROM advanced WHERE bpm IS NOT NULL", conn)
    adv = adv.sort_values("mp").drop_duplicates(["season", "key"], keep="last")
    q = p.assign(season=p["y"].map(_label), key=p["name"].map(key)).merge(adv, on=["season", "key"])
    q = q[q["mp"] > 500]
    if len(q) < 1000:
        return None
    x, w = _inputs(q), q["mp"].to_numpy(float)
    mu, sd = x.mean(0), x.std(0)
    design = lambda a: np.column_stack([np.ones(len(a)), (a - mu) / sd])
    z = design(x)
    keep = np.eye(z.shape[1])
    keep[0, 0] = 0
    solve = lambda y: np.linalg.solve((z * w[:, None]).T @ z + keep, (z * w[:, None]).T @ y)
    b, d = solve(q["bpm"].to_numpy()), solve(q["dbpm"].to_numpy())
    return lambda players: (design(_inputs(players)) @ b, design(_inputs(players)) @ d)


def add_cast(p):
    """help: the best impact rating among his teammates who play regularly.
    cast: the average rating of everyone else on the team, by minutes."""
    p = p.reset_index(drop=True)
    total = p["impact"] * p["min"]
    team = [p["y"], p["team"]]
    p["cast"] = (total.groupby(team).transform("sum") - total) / (p["min"].groupby(team).transform("sum") - p["min"]).clip(lower=1)
    # the team's two best regulars: his best teammate is the first who isn't him
    top = p[p["mpg"] >= 22].sort_values("impact", ascending=False)
    top = top.assign(place=top.groupby(["y", "team"]).cumcount())
    first, second = (top[top["place"] == n].set_index(["y", "team"])[["player_id", "name", "impact"]] for n in (0, 1))
    at = pd.MultiIndex.from_frame(p[["y", "team"]])
    one, two = first.reindex(at).reset_index(drop=True), second.reindex(at).reset_index(drop=True)
    himself = one["player_id"] == p["player_id"]
    p["help"] = two["impact"].where(himself, one["impact"]).fillna(-3.0).astype(float)
    p["mate"] = two["name"].where(himself, one["name"]).fillna("")
    return p


def add_clutch(conn, p, day=None):
    """clutch: points in the last five minutes of close games, per team game.
    Missing for seasons not read yet."""
    from engine import clutch as C
    try:
        got = C.points(conn, int(p["y"].min()), int(p["y"].max()), day)
    except Exception:
        got = {}
    years = {y for y, _ in got}
    p["clutch"] = [got.get((y, i), 0) / tg if y in years else np.nan for y, i, tg in zip(p["y"], p["player_id"], p["tg"])]
    return p


def surprise(past, winners, uses, years):
    """How well the winners of `years` are called with each hidden in turn
    (log-likelihood: closer to 0 is better)."""
    total = 0.0
    for y in years:
        r = _rank(past[past["y"] == y], learn(past[past["y"] != y], winners, uses), uses)
        hit = r.index[r["player_id"] == winners[y]]
        if len(hit):
            s = r["score"].to_numpy()
            total += s[hit[0]] - (s.max() + np.log(np.exp(s - s.max()).sum()))
    return total


def clutch_counts(full, winners, uses):
    """Whether clutch scoring helps call past MVPs: None until enough seasons
    are read to ask, else True or False."""
    years = [int(y) for y in sorted(full[full["clutch"].notna()]["y"].unique()) if y in winners]
    if len(years) < CLUTCH_SEASONS:
        return None
    past = candidates(full, [*uses, "clutch"])
    return surprise(past, winners, [*uses, "clutch"], years) > surprise(past, winners, uses, years) + 1


# ---------------------------------------------------------------- learning who wins

def candidates(p, uses):
    """Regulars, with each number as distance from that season's regulars."""
    q = p[(p["part"] >= 0.5) & (p["mpg"] >= 22)].copy()
    for k in uses:
        by = q.groupby("y")[k]
        # a season without this number (clutch before 2002-03) says nothing either way
        q[f"z_{k}"] = ((q[k] - by.transform("mean")) / by.transform("std")).fillna(0.0)
    return q


def learn(q, winners, uses, l2=1.0):
    """Weights making the real winners the likeliest choice in their seasons."""
    z, w = q[[f"z_{k}" for k in uses]].to_numpy(), np.zeros(len(uses))
    y = np.array([winners.get(a) == b for a, b in zip(q["y"], q["player_id"])])
    years = q["y"].to_numpy()
    groups = [i for i in (np.flatnonzero(years == s) for s in np.unique(years)) if y[i].any()]

    def fit(w):
        out = -l2 / 2 * w @ w
        for i in groups:
            s = z[i] @ w
            out += s[y[i]].sum() - (s.max() + np.log(np.exp(s - s.max()).sum()))
        return out
    now = fit(w)
    for _ in range(60):
        grad, hess = -l2 * w, -l2 * np.eye(len(w))
        for i in groups:
            s = z[i] @ w
            p = np.exp(s - s.max())
            p /= p.sum()
            mean = p @ z[i]
            grad += z[i][y[i]].sum(0) - mean
            hess -= (z[i] * p[:, None]).T @ z[i] - np.outer(mean, mean)
        step, size = np.linalg.solve(hess, grad), 1.0
        while size > 1e-4 and fit(w - size * step) < now:
            size /= 2
        w = w - size * step
        new = fit(w)
        if new - now < 1e-7:
            break
        now = new
    return w


def _rank(q, w, uses):
    s = q[[f"z_{k}" for k in uses]].to_numpy() @ w
    return q.assign(score=s).sort_values("score", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- the rankings

def _best(q, col, row):
    """"the league's best", "third-best" for his place among regulars, to fifth."""
    n = int((q[col] > row[col]).sum()) + 1
    return {1: "best", 2: "second-best", 3: "third-best", 4: "fourth-best", 5: "fifth-best"}.get(n)


def _why(row, q, award, w, uses):
    """His case in a few plain pieces, the ones that count most for him first."""
    say = {
        "pts_pg": f"{row['pts_pg']:.1f} points", "reb_pg": f"{row['reb_pg']:.1f} rebounds", "ast_pg": f"{row['ast_pg']:.1f} assists",
        "blk_pg": f"{row['blk_pg']:.1f} blocks", "stl_pg": f"{row['stl_pg']:.1f} steals", "dreb_pg": f"{row['dreb_pg']:.1f} defensive rebounds",
        "help": "no second star" if row.get("z_help", 0) < -0.5 else None,
        "wp": f"team is {int(row['tw'])}-{int(row['tg'] - row['tw'])}",
    }
    for col, noun in (("impact", "impact rating"), ("defense", "defensive rating"), ("rts", "scoring efficiency"), ("team_d", "team defense")):
        n = _best(q if col != "team_d" else q.drop_duplicates("team"), col, row)
        if n:
            say[col] = f"{n} {noun}"
    push = {k: w[i] * row[f"z_{k}"] for i, k in enumerate(uses) if say.get(k)}
    return [say[k] for k in sorted(push, key=push.get, reverse=True)[:4] if push[k] > 0]


def _storylines(row, teams, clutch):
    """What the box score doesn't say: how he does late in close games, and who he has around him."""
    out = []
    c = clutch.get(row["player_id"])
    if c:
        out.append(f"Clutch: {c['pts']} points, {_nth(c['rank'])} in the league")
    if row["mate"]:
        out.append(f"Supporting cast: {_nth(int((teams['cast'] > row['cast']).sum()) + 1)} of {len(teams)}, best teammate {row['mate']}")
    return out


def _nth(n):
    from engine.upcoming import ordinal
    return ordinal(n)


def scale(past, winners):
    """What one hundred points is: the average score of past winners as of today's
    date. The score is a sum, so half the points is half the case, not half the chance."""
    won = [s for y, i, s in zip(past["y"], past["player_id"], past["score"]) if winners.get(y) == i]
    typical = float(np.mean(won)) if won else 0.0
    return typical if typical > 0 else None


def race(conn, award, today, early, week, full):
    from engine import clutch as C
    uses = list(AWARDS[award]["uses"])
    winners = {int(s[:4]): int(p) for s, p in conn.execute("SELECT season, player_id FROM player_awards WHERE award = ?", (award,))}
    counts = clutch_counts(full, winners, uses) if award == "mvp" else None
    if counts:
        uses.append("clutch")
    # every other team's best player's cast, to place his against
    teams = today[today["mpg"] >= 22].sort_values("impact", ascending=False).drop_duplicates("team")
    late = {r["player_id"]: r for r in C.season(conn, CURRENT_SEASON).to_dict("records")} if award == "mvp" else {}
    past = candidates(full[full["y"] < int(CURRENT_SEASON[:4])], uses)
    w = learn(past, winners, uses)
    q = candidates(today, uses)
    ranked = _rank(q, w, uses)
    last = _rank(candidates(week, uses), w, uses) if week is not None else None
    before = {r.player_id: (i, r.score) for i, r in enumerate(last.itertuples(), 1)} if last is not None else {}
    # the test: hide each season, learn from the others, rank it as of this date
    places, now = [], candidates(early, uses)
    for year in sorted(set(now["y"]) & set(winners)):
        r = _rank(now[now["y"] == year], learn(past[past["y"] != year], winners, uses), uses)
        hit = r.index[r["player_id"] == winners[year]]
        places.append(int(hit[0]) + 1 if len(hit) else 99)
    hundred = scale(_rank(now, w, uses), winners)
    points = lambda score: round(100 * float(score) / hundred, 1) if hundred else None
    out = []
    for r in ranked.to_dict("records"):
        missed = int(r["tg"] - r["gp"])
        if missed > MAX_MISSED:
            continue                    # can't reach 65 games any more
        old, then = before.get(r["player_id"], (None, None))
        out.append({"rank": len(out) + 1, "points": points(r["score"]), "points_was": None if then is None else points(then), "player": r["name"], "player_id": int(r["player_id"]), "team": r["team"],
                    "why": _why(r, q, award, w, uses), "was": old,
                    "story": _storylines(r, teams, late) if award == "mvp" else [],
                    "note": f"has missed {missed} games; more than {MAX_MISSED} rules him out" if missed >= 8 else ""})
        if len(out) == SHOWN:
            break
    order = sorted(zip(uses, w), key=lambda t: -abs(t[1]))
    words = {"pts_pg": "scoring", "reb_pg": "rebounds", "ast_pg": "assists", "rts": "scoring efficiency", "wp": "his team's record",
             "part": "games played", "impact": "our impact rating", "blk_pg": "blocks", "stl_pg": "steals", "dreb_pg": "defensive rebounds",
             "team_d": "his team's defense", "mpg": "minutes", "defense": "our defensive rating", "help": "not having a second star",
             "clutch": "clutch scoring"}
    n = len(places)
    top3, top5 = sum(x <= 3 for x in places), sum(x <= 5 for x in places)
    return {"id": award, "name": AWARDS[award]["name"], "players": out,
            "check": f"At this point in {n} past seasons, the eventual winner was in its top three {top3} times and its top five {top5}.",
            "weights": [words[k] for k, v in order if (v < 0) == (k == "help")], "clutch": counts}


def build(conn):
    """Both rankings, or None early in a season or without the data."""
    year = int(CURRENT_SEASON[:4])
    have = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if not {"games", "advanced", "player_awards"} <= have:
        return None
    today = table(conn, year, year)
    if today.empty or today.drop_duplicates("team")["tg"].median() < 10:
        return None
    last = int(today["last_day"].max())
    day = pd.Timestamp(str(last))
    full = table(conn, FIRST, year - 1)
    rate = fit_ratings(conn, full)
    if rate is None:
        return None
    early = table(conn, FIRST, year - 1, day.strftime("%m-%d"))
    # seasons that started late have too little to go on by this date
    early = early[early.groupby("y")["tg"].transform("median") >= 15]
    ago = day - pd.Timedelta(days=7)
    week = table(conn, year, year, ago.strftime("%m-%d"))
    def finish(p, day=None):
        p["impact"], p["defense"] = rate(p)
        return add_clutch(conn, add_cast(p), day)
    full, today = finish(full), finish(today)
    early, week = finish(early, day.strftime("%m-%d")), finish(week, ago.strftime("%m-%d"))
    races = [race(conn, a, today, early, week, full) for a in AWARDS]
    clutch = {None: "Shown but not counted yet: past seasons are still loading, and it has to help call past winners first.",
              True: "Counted, because it helped call past winners.",
              False: "Shown but not counted: it didn't help call past winners."}[races[0]["clutch"]]
    return {"as_of": day.strftime("%Y-%m-%d"), "week_ago": ago.strftime("%Y-%m-%d"), "races": races, "method": [
        {"title": "Learn from the winners", "text": f"Every winner since {_label(FIRST)}, against everyone else who played regularly that season. The model finds what set "
                                                    "the winners apart. For MVP, in order: " + ", ".join(races[0]["weights"]) + ". For defense: " + ", ".join(races[1]["weights"]) + "."},
        {"title": "Points", "text": "100 points is the average past winner at this point of his season, and 0 is an average regular. A player can pass 100. "
                                    "Points add up his case, so the gaps mean something: a player with 90 is close behind one with 95, and well ahead of one with 60."},
        {"title": "Our own ratings", "text": "Impact and defensive ratings are ours: built from box scores to track Basketball-Reference's box plus-minus, so they're up to date every morning."},
        {"title": "Supporting cast", "text": "For MVP, a strong best teammate counts against a player: winners have tended to be the only star. "
                                             "The cast ranking averages our impact rating over the rest of his team, by minutes."},
        {"title": "Clutch", "text": f"Scoring in the last five minutes with the score within five points. {clutch}"},
        {"title": "Test it", "text": " ".join(f"{r['name']}: {r['check'][0].lower()}{r['check'][1:]}" for r in races) + " Each season was hidden from the model before it was ranked."},
        {"title": "What it can't see", "text": "Votes also turn on reputation, big moments and who won last year. Defense shows up least in box scores, so trust that list less."},
        {"title": "No odds here", "text": "This ranks how strong each case is on the numbers. It isn't a forecast of the vote, so there are no chances attached."}]}
