"""Power rankings built for the playoffs, not the standings.

Two layers. The first moves the ranking; the second is there to read.

Universal: things that have to matter in any era and for any style. Each was
tested by calling every postseason since 1997 from only the ones before it
(back to 1985):

    counted       scoring margin with blowouts capped, record, how much better
                  the team is with its best three playing together, honors
                  its rotation has won in earlier seasons
    added nothing playoff minutes (once honors are in), star power, age, continuity, depth, who is out at the end,
                  recent form, close games, last year's run, steadiness

The weights are learned from past seasons at this same point of the schedule,
because a record says less in December than in April and experience says more.

Era: what champions of the last 5, 10 and 15 years were good at. 18 style
stats were given weights learned only from those years. The best, opponents'
two-point accuracy, helped most over 5 years; the best of 18 random columns
does as well 5, 19 and 28 times in 100 over 5, 10 and 15. That's one to watch,
not one to count, so the era stats are shown (`profile`) and never move a team.

Injuries: a player who won't be back for the playoffs (engine/injuries.py)
takes his honors with him, and the margin and record he helped build are
lowered by what his team would have lost without him. That cost is measured:
over 3,202 times since 1985 a regular missed 8 or more games, his team's
capped margin fell by COST for each point he was worth. Doing the same for
players who missed whole postseasons improved the calls since 1997 (log
likelihood -223.1 to -219.4); half or one and a half times the cost did less.
Anyone due back in time changes nothing. Injury risk is only a flag beside the
ranking: from who missed serious playoff time among regulars since 1997, it's
the games a player has missed this season and in the last three.
"""

import numpy as np
import pandas as pd

from engine import award_race as A
from engine.vocab import CURRENT_SEASON

FIRST = 1984            # the first season learned from
CALLED = 1996           # the first postseason called in a test, from the ones before it
HURT_FIRST = 1996       # the first season of the injury history
USES = ["capped", "wp", "whole", "honors"]
TRIED = ["tested", "stars", "threes", "cold", "form", "missed", "p3", "p2", "o2p"]      # tested, didn't help
BLOWOUT = 15            # a win by more than this counts as this
COLD = 0.08             # this far under its own three-point percentage is a cold night
SHRINK = 10             # games of its overall margin mixed into "at full strength"
HONORS = {"mvp": 5, "finals_mvp": 5, "all_nba": 3, "all_defensive": 3}     # how many seasons back each one counts
ROTATION = 20           # minutes a game to count as in the rotation, among the top eight
COST = 0.52             # points of capped margin lost per point (above a replacement) of a missing regular
WINS_PER_POINT = 0.043  # of capped margin, in winning percentage
YEARS_BACK = 6          # playoff minutes counted
REGULAR = 22            # minutes a game


def _label(year):
    return f"{year}-{str(year + 1)[-2:]}"


def _cut(y, day):
    """The date in season y that `day` ("12-23") falls on, or its end."""
    if not day:
        return pd.Timestamp(year=y + 1, month=10, day=1)
    m, d = map(int, day.split("-"))
    return pd.Timestamp(year=y if m >= 9 else y + 1, month=m, day=d)


def read(conn, first):
    """Everything the ranking needs, once: player-games, team-games, playoff minutes."""
    g = pd.read_sql("SELECT CAST(substr(season_id, 2) AS INTEGER) AS y, game_id, player_id, player_name, substr(matchup, 1, 3) AS team, "
                    "game_date, min, fg3a, fg3m, fga, fgm FROM games WHERE season_id >= ?", conn, params=[f"2{first - 3}"])
    g["date"] = pd.to_datetime(g.pop("game_date"), format="%b %d, %Y")
    t = pd.read_sql("SELECT CAST(substr(season, 1, 4) AS INTEGER) AS y, game_id, game_date, team, wl, plus_minus AS margin FROM team_games "
                    "WHERE season >= ? AND wl IS NOT NULL", conn, params=[_label(first - 3)])
    t["date"] = pd.to_datetime(t.pop("game_date"))
    p = pd.read_sql("SELECT CAST(substr(season_id, 2) AS INTEGER) AS y, game_id, player_id, substr(matchup, 1, 3) AS team, "
                    "substr(matchup, -3) AS opp, game_date, wl, min, pts FROM playoff_games WHERE season_id >= ?", conn,
                    params=[f"4{first - YEARS_BACK}"])
    won = {}
    for player, award, season in conn.execute("SELECT player_id, award, season FROM player_awards"):
        won.setdefault((award, int(player)), set()).add(int(season[:4]))
    return {"games": g, "teams": t, "playoffs": p, "awards": won}


def honors(won, players, y):
    """Honors `players` had won before season y: one for a recent MVP, one for a
    recent Finals MVP, and one for each player with a recent All-NBA or
    All-Defensive season. This season's don't count: they come out too late."""
    has = lambda award, back: sum(any(y - back <= k < y for k in won.get((award, int(i)), ())) for i in players)
    return sum(min(has(a, n), 1) if "mvp" in a else has(a, n) for a, n in HONORS.items())


def missed(data):
    """{(season, player id): share of his team's games missed}, whole seasons.
    Only seasons he was a regular: a bench player's empty nights aren't injuries."""
    n = data["teams"].groupby(["y", "team"]).size()
    s = data["games"].groupby(["y", "player_id"]).agg(gp=("min", "size"), total=("min", "sum"), team=("team", "last"))
    s = s[s["total"] / s["gp"] >= 20]
    return {k: 1 - min(r.gp / n.get((k[0], r.team), 82), 1) for k, r in zip(s.index, s.itertuples())}


def teams(data, impact, years, day=None, out=frozenset()):
    """One row per team-season as of `day`: the margin and what the ranking adds
    to it. out: ids of players who won't be back, left out of the rotation, with
    what losing them costs in `loss` (see `rate`)."""
    po = data["playoffs"].groupby(["y", "player_id"])["min"].sum()
    rows = []
    for y in years:
        cut = _cut(y, day)
        gy = data["games"][(data["games"]["y"] == y) & (data["games"]["date"] <= cut)]
        ty = data["teams"][(data["teams"]["y"] == y) & (data["teams"]["date"] <= cut)]
        box = gy.groupby(["game_id", "team"])[["fg3a", "fg3m", "fga", "fgm"]].sum()
        both_teams = box.groupby("game_id").sum()
        season = data["teams"][data["teams"]["y"] == y].groupby("team")["wl"].agg(lambda x: (x == "W").mean())
        latest = gy.sort_values("date").drop_duplicates("player_id", keep="last").set_index("player_id")["team"]
        for team, tg in ty.groupby("team"):
            if len(tg) < 10:
                continue
            tg = tg.sort_values("date")
            mine = gy[gy["team"] == team]
            p = mine.groupby("player_id").agg(name=("player_name", "last"), gp=("min", "size"), total=("min", "sum")).reset_index()
            lately = set(mine[mine["date"] >= tg["date"].iloc[-min(15, len(tg))]]["player_id"])
            p["mpg"], p["impact"] = p["total"] / p["gp"], [impact.get((y, i), -2.0) for i in p["player_id"]]
            now = p[(p["gp"] >= min(10, len(tg) / 3)) & p["player_id"].isin(lately)]
            gone = p[p["player_id"].isin(out) & (p["mpg"] >= ROTATION) & (p["player_id"].map(latest) == team)]
            loss = COST * float(((gone["impact"] + 2).clip(lower=0) * gone["mpg"] / 48 * gone["gp"] / len(tg)).sum())
            now = now[~now["player_id"].isin(out)]
            best = now[now["mpg"] >= REGULAR].nlargest(3, "impact")
            if len(best) < 3:
                best = now.nlargest(3, "mpg")
            both = mine[mine["player_id"].isin(best["player_id"])].groupby("game_id").size()
            whole = tg[tg["game_id"].isin(both[both == len(best)].index)]
            net = tg["margin"].mean()
            shots = box.xs(team, level="team") if len(mine) else box.iloc[:0].droplevel("team")
            own = shots.sum()
            against = (both_teams.loc[shots.index] - shots).sum()
            twos = lambda x: float((x["fgm"] - x["fg3m"]) / max(x["fga"] - x["fg3a"], 1))
            usual = shots["fg3m"].sum() / max(shots["fg3a"].sum(), 1)
            cold = tg[tg["game_id"].isin(shots[shots["fg3m"] / shots["fg3a"].clip(lower=1) < usual - COLD].index)]
            five = p.nlargest(5, "total")
            old = now.nlargest(6, "mpg")
            rotation = now.nlargest(8, "mpg")
            rotation = rotation[rotation["mpg"] >= ROTATION]["player_id"]
            won = data.get("awards", {})
            rows.append({"y": y, "team": team, "w": int((tg["wl"] == "W").sum()), "l": int((tg["wl"] == "L").sum()), "net": net,
                         "capped": tg["margin"].clip(-BLOWOUT, BLOWOUT).mean(), "seed": season[team], "loss": loss, "gone": list(gone.sort_values("impact", ascending=False)["name"]),
                         "p3": float(own["fg3m"] / max(own["fg3a"], 1)), "p2": twos(own), "o2p": -twos(against),
                         "whole": (whole["margin"].sum() + net * SHRINK) / (len(whole) + SHRINK) - net, "whole_n": len(whole),
                         "whole_w": int((whole["wl"] == "W").sum()), "together": list(best["name"]),
                         "tested": float(np.mean([sum(po.get((k, i), 0) for k in range(y - YEARS_BACK, y)) for i in old["player_id"]] or [0])),
                         "honors": honors(won, rotation, y),
                         "had_mvp": any(k < y for i in rotation for k in won.get(("mvp", int(i)), ())),
                         "stars": float(best["impact"].mean()) if len(best) else -2.0,
                         "threes": float(shots["fg3a"].sum() / max(shots["fga"].sum(), 1)),
                         "cold": (cold["margin"].sum() + net * SHRINK) / (len(cold) + SHRINK) - net,
                         "cold_w": int((cold["wl"] == "W").sum()), "cold_l": int((cold["wl"] == "L").sum()),
                         "form": tg["margin"].tail(20).mean() - net, "missed": float(1 - five["gp"].clip(upper=len(tg)).mean() / len(tg)),
                         "core": [(int(r.player_id), r.name_, r.impact) for r in now.nlargest(5, "mpg").rename(columns={"name": "name_"}).itertuples()]})
    out = pd.DataFrame(rows)
    out["wp"] = out["w"] / (out["w"] + out["l"])
    return out


def series(data):
    """Every playoff series since FIRST: season, team a, team b, whether a won."""
    p = data["playoffs"]
    g = p[p["y"] >= FIRST].drop_duplicates(["game_id", "team"])
    s = g[g["team"] < g["opp"]].groupby(["y", "team", "opp"])["wl"].agg(w=lambda x: (x == "W").sum(), n="size").reset_index()
    return s.assign(won=s["w"] * 2 > s["n"])


def _pairs(t, s, cols):
    at = t.set_index(["y", "team"])
    s = s[[(y, a) in at.index and (y, b) in at.index for y, a, b in zip(s["y"], s["team"], s["opp"])]]
    a, b = (at.loc[list(zip(s["y"], s[k]))].reset_index(drop=True) for k in ("team", "opp"))
    d = a[cols] - b[cols]
    at_home = "seed" if "seed" in t else "wp"        # by the final record, whatever day `t` is from
    d["home"] = np.sign(a[at_home] - b[at_home])
    return s, d


def _logit(x, y, l2=2.0):
    w = np.zeros(x.shape[1])
    for _ in range(40):
        p = 1 / (1 + np.exp(-x @ w))
        step = np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + l2 * np.eye(len(w)), x.T @ (y - p) - l2 * w)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return w


def learn(t, s, cols=USES):
    """{column: weight} from who won each series (home court fitted alongside, then left out)."""
    s, d = _pairs(t, s, cols)
    sd = d.std().replace(0, 1.0)            # a column that never differs says nothing
    w = _logit((d / sd).to_numpy(), s["won"].to_numpy(float))
    return {c: w[i] / sd[c] for i, c in enumerate(cols)}


def rate(t, w):
    """Each team's score. Players who won't be back come off the margin and record."""
    if "loss" in t:
        t = t.assign(capped=t["capped"] - t["loss"], wp=t["wp"] - t["loss"] * WINS_PER_POINT)
    return sum(t[c] * v for c, v in w.items())


def tests(t, s, extra, cols=USES):
    """Call each postseason since CALLED from only the ones before it. Returns
    (log-likelihood, share called right, series) with `extra` added to cols."""
    s, d = _pairs(t, s, [*cols, *extra])
    x, y, year = (d / d.std().replace(0, 1.0)).to_numpy(), s["won"].to_numpy(float), s["y"].to_numpy()
    total = right = n = 0
    for k in np.unique(year):
        if k < max(CALLED, year.min() + 5):
            continue
        p = 1 / (1 + np.exp(-x[year == k] @ _logit(x[year < k], y[year < k])))
        hit = y[year == k] == 1
        total += np.log(np.where(hit, p, 1 - p)).sum()
        right += ((p > 0.5) == hit).sum()
        n += len(p)
    return float(total), right / max(n, 1), n


# ---------------------------------------------------------------- injury risk

SERIOUS = 0.2           # share of his team's playoff games
BANDS = ((0.05, "under 5%"), (0.12, "5 to 12%"), (0.25, "12 to 25%"), (0.40, "25 to 40%"), (1.01, "over 40%"))


def band(share):
    return next(name for top, name in BANDS if share < top)


def injuries(data, share):
    """Who missed serious playoff time, among 30-minute regulars on playoff
    teams who were healthy when the season ended: by the games he'd missed that
    season, and in the three before. [{what, band, players, hurt}]."""
    g, t, p = data["games"], data["teams"], data["playoffs"]
    end, n = t.groupby(["y", "team"])["date"].max(), p.groupby(["y", "team"])["game_id"].nunique()
    played = p[p["min"] > 0].groupby(["y", "team", "player_id"])["game_id"].nunique()
    s = g[g["y"] >= HURT_FIRST].groupby(["y", "player_id", "team"]).agg(gp=("min", "size"), total=("min", "sum"), last=("date", "max")).reset_index()
    s = s.sort_values("last").drop_duplicates(["y", "player_id"], keep="last")
    s = s[(s["total"] / s["gp"] >= 30) & np.array([(y, k) in n.index for y, k in zip(s["y"], s["team"])])]
    s = s[[(end[y, k] - d).days <= 8 for y, k, d in zip(s["y"], s["team"], s["last"])]]
    s["hurt"] = [1 - played.get((y, k, i), 0) / n[y, k] > SERIOUS for y, k, i in zip(s["y"], s["team"], s["player_id"])]
    s["this"] = [share.get((y, i), 0) for y, i in zip(s["y"], s["player_id"])]
    s["past"] = [past(share, y, i) for y, i in zip(s["y"], s["player_id"])]
    out = []
    for what in ("this", "past"):
        q = s.dropna(subset=[what])
        by = q.groupby(q[what].map(band))["hurt"].agg(["size", "sum"])
        out += [{"what": what, "band": b, "players": int(by.loc[b, "size"]), "hurt": int(by.loc[b, "sum"])} for _, b in BANDS if b in by.index]
    return out


def past(share, y, player):
    """His share of games missed over the three seasons before, or None."""
    got = [share[k, player] for k in range(y - 3, y) if (k, player) in share]
    return float(np.mean(got)) if got else None


def risk(row, share, data, y, cut):
    """The regulars worth worrying about: [{player, level, why}]."""
    out = []
    mine = data["games"][(data["games"]["y"] == y) & (data["games"]["date"] <= cut) & (data["games"]["team"] == row["team"])]
    tg = data["teams"][(data["teams"]["y"] == y) & (data["teams"]["date"] <= cut) & (data["teams"]["team"] == row["team"])].sort_values("date")
    regulars = mine.groupby("player_id").agg(name=("player_name", "last"), gp=("min", "size"), total=("min", "sum"), first=("date", "min"), last=("date", "max"))
    regulars = regulars[(regulars["total"] / regulars["gp"] >= 26) & (regulars["gp"] >= 5)].sort_values("total", ascending=False)
    for r in regulars.itertuples():
        since = tg[tg["date"] >= (r.first if r.first > tg["date"].iloc[min(4, len(tg) - 1)] else tg["date"].iloc[0])]
        now, before = 1 - min(r.gp / max(len(since), 1), 1), past(share, y, r.Index)
        out_for = int((tg["date"] > r.last).sum())
        if out_for >= 3:
            out.append({"player": r.name, "level": "out", "why": f"out for the last {out_for} games"})
        elif before is not None and before >= 0.25 or now >= 0.40:
            why = f"missed {before:.0%} of games over the last three seasons" if before is not None and before >= 0.25 else f"has missed {len(since) - r.gp} of {len(since)} games"
            out.append({"player": r.name, "level": "high", "why": why})
    return sorted(out, key=lambda x: x["level"] != "out")[:3]


# ---------------------------------------------------------------- the page

def build(conn):
    """The rankings with their reasons and flags, or None too early or without the data."""
    have = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if not {"games", "team_games", "playoff_games", "advanced", "player_awards"} <= have:
        return None
    y = int(CURRENT_SEASON[:4])
    data = read(conn, FIRST)
    now = data["teams"][data["teams"]["y"] == y]
    if now.empty or now.groupby("team").size().median() < 10:
        return None
    day = now["date"].max()
    train = A.table(conn, A.FIRST, y - 1)
    ratings = A.fit_ratings(conn, train)
    if ratings is None:
        return None

    def impact(p):
        return dict(zip(zip(p["y"], p["player_id"]), ratings(p)[0]))
    whole_seasons = teams(data, impact(train), range(FIRST, y))
    s = series(data)
    md = day.strftime("%m-%d")
    early = at_this_point(conn, data, ratings, md)
    w = learn(early, s)
    base, plain, standings = (tests(whole_seasons, s, [], c) for c in (USES, ["net"], ["wp"]))
    dropped = {k: tests(whole_seasons, s, [k])[0] - base[0] for k in TRIED}

    from engine.advanced import key
    from engine.injuries import out_for_playoffs
    lost = out_for_playoffs(conn, y, day)
    last = data["games"][data["games"]["y"] == y].groupby(["player_id", "player_name"])["date"].max().reset_index()
    last = last[last["player_name"].map(key).isin(lost)]

    def table(d, injured=True):
        md = d.strftime("%m-%d")
        # anyone who played after `d` wasn't out yet
        out = set(last[last["date"] <= d]["player_id"]) if injured else set()
        t = teams(data, impact(A.table(conn, y, y, md)), [y], md, out)
        return t.assign(score=rate(t, w)).sort_values("score", ascending=False).reset_index(drop=True)
    t, before = table(day), table(day - pd.Timedelta(days=7))
    was = {r.team: i for i, r in enumerate(before.itertuples(), 1)}
    healthy = table(day, injured=False).set_index("team")["score"] if len(last) else {}
    share = missed(data)
    # one number: 50 is an average team, and 10 points is one step (a standard
    # deviation) among every team since FIRST at this point of its season
    usual = rate(early, w)
    strength = lambda score: round(float(min(max(50 + 10 * (score - usual.mean()) / usual.std(), 1), 99)), 1)
    t["health"] = -t["missed"]
    place = lambda col: t[col].rank(ascending=False, method="min").astype(int)
    places = {k: place(k) for k in ("capped", "wp", "whole", "honors", "tested", "stars", "form", "health", "threes", "p3", "p2", "o2p", "cold")}
    by_record, margin, decorated, threes, full = place("wp"), place("capped"), place("honors"), place("threes"), place("whole")
    out = []
    for i, r in t.iterrows():
        why = [f"{A._nth(margin[i])} in scoring margin", f"{A._nth(decorated[i])} in recent honors"]
        if r["whole_n"] >= 5 and abs(r["whole"]) >= 0.4:
            why.append(f"{'better' if r['whole'] > 0 else 'no better'} with {', '.join(x.split()[-1] for x in r['together'])} all playing: {r['whole_w']}-{r['whole_n'] - r['whole_w']}")
        metrics = [
            {"id": "capped", "name": "Scoring margin, blowouts capped", "value": f"{r['capped']:+.1f}", "counts": True},
            {"id": "wp", "name": "Record", "value": f"{r['w']}-{r['l']}", "counts": True},
            {"id": "whole", "name": "Lift with best three playing", "value": f"{r['whole']:+.1f}", "counts": True},
            {"id": "honors", "name": "Recent honors in the rotation", "value": str(int(r["honors"])), "counts": True},
            {"id": "tested", "name": "Playoff experience", "value": f"{r['tested']:,.0f} min", "counts": False},
            {"id": "stars", "name": "Star power", "value": f"{r['stars']:+.1f}", "counts": False},
            {"id": "form", "name": "Recent form", "value": f"{r['form']:+.1f}", "counts": False},
            {"id": "health", "name": "Health so far", "value": f"{r['missed'] * (r['w'] + r['l']) * 5:.0f} missed", "counts": False},
            {"id": "threes", "name": "Share of shots from three", "value": f"{r['threes'] * 100:.0f} in 100", "counts": False},
            {"id": "p3", "name": "Three-point accuracy", "value": f"{r['p3'] * 100:.1f}%", "counts": False},
            {"id": "p2", "name": "Two-point accuracy", "value": f"{r['p2'] * 100:.1f}%", "counts": False},
            {"id": "o2p", "name": "Opponents' two-point accuracy", "value": f"{-r['o2p'] * 100:.1f}%", "counts": False},
            {"id": "cold", "name": "Cold three-point nights", "value": f"{r['cold_w']}-{r['cold_l']}", "counts": False}]
        for m in metrics:
            m["rank"] = int(places[m["id"]][i])
        out.append({"rank": i + 1, "team": r["team"], "strength": strength(r["score"]), "metrics": metrics, "gone": {"players": r["gone"], "cost": round(strength(healthy[r["team"]]) - strength(r["score"]), 1)} if r["gone"] else None, "was": was.get(r["team"]), "record": f"{r['w']}-{r['l']}", "record_rank": int(by_record[i]),
                    "why": why, "risk": [x for x in risk(r, share, data, y, day) if x["player"] not in r["gone"]],
                    "threes": {"rank": int(threes[i]), "w": r["cold_w"], "l": r["cold_l"]}})
    names = champions_names(conn)
    for r in out:
        r["name"] = names(r["team"])
    body = {"as_of": day.strftime("%Y-%m-%d"), "teams": out, "injuries": injuries(data, share),
            "check": {"series": base[2], "right": round(base[1] * base[2]), "plain": round(plain[1] * plain[2]), "standings": round(standings[1] * standings[2]), "dropped": sorted(dropped, key=dropped.get)},
            "champions": champions(conn, early, s), "profile": profile(conn, whole_seasons),
            "toronto": toronto(conn, whole_seasons, learn(whole_seasons[whole_seasons["y"] < 2018], s[s["y"] < 2018]))}
    return {**body, "method": method(body, nights(conn))}


def champions_names(conn):
    from engine import champions as C
    names = C.team_names(conn)
    return lambda t: C.team_name(names, t, CURRENT_SEASON)


def toronto(conn, t, w):
    """The 2018-19 Raptors on every measure: a champion the standings had second."""
    q = t[t["y"] == 2018]
    if "TOR" not in set(q["team"]):
        return None
    q = q.assign(score=rate(q, w))
    at = lambda col: int(q[col].rank(ascending=False, method="min")[q["team"] == "TOR"].iloc[0])
    r = q[q["team"] == "TOR"].iloc[0]
    games = conn.execute("SELECT t.wl, EXISTS(SELECT 1 FROM games g WHERE g.game_id = t.game_id AND g.player_name = 'Kawhi Leonard') "
                         "FROM team_games t WHERE t.season = '2018-19' AND t.team = 'TOR'").fetchall()
    rec = lambda k: f"{sum(a == 'W' for a, b in games if b == k)}-{sum(a == 'L' for a, b in games if b == k)}"
    return {"record": f"{r['w']}-{r['l']}", "record_rank": at("wp"), "margin": at("net"), "tested": at("tested"), "ours": at("score"),
            "with": rec(1), "without": rec(0)}


def nights(conn):
    """Playoff games since 2012-13 by how the threes fell: whether teams that
    shoot a lot of them have more cold nights, how those go, and what the
    survivors did instead."""
    g = pd.read_sql("SELECT CAST(substr(season_id, 2) AS INTEGER) AS y, game_id, substr(matchup, 1, 3) AS team, wl, SUM(fg3a) AS a3, SUM(fg3m) AS m3, "
                    "SUM(fga) AS a, SUM(fgm) AS m FROM playoff_games WHERE season_id >= '42012' GROUP BY game_id, team", conn)
    r = pd.read_sql("SELECT CAST(substr(season_id, 2) AS INTEGER) AS y, substr(matchup, 1, 3) AS team, SUM(fg3a) * 1.0 / SUM(fga) AS volume, "
                    "SUM(fg3m) * 1.0 / SUM(fg3a) AS usual, (SUM(fgm) - SUM(fg3m)) * 1.0 / (SUM(fga) - SUM(fg3a)) AS inside FROM games "
                    "WHERE season_id >= '22012' GROUP BY season_id, team", conn)
    r["third"] = r.groupby("y")["volume"].rank(pct=True)
    g = g.merge(r, on=["y", "team"])
    g["cold"] = g["m3"] / g["a3"].clip(lower=1) < g["usual"] - COLD
    g["twos"] = (g["m"] - g["m3"]) / (g["a"] - g["a3"]).clip(lower=1) >= g["inside"]
    out = {}
    for name, q in (("most", g[g["third"] > 2 / 3]), ("fewest", g[g["third"] <= 1 / 3])):
        c = q[q["cold"]]
        out[name] = {"games": len(q), "cold": len(c), "won": int((c["wl"] == "W").sum())}
    c = g[(g["third"] > 2 / 3) & g["cold"]]
    out["made_twos"], out["missed_twos"] = ({"games": len(q), "won": int((q["wl"] == "W").sum())} for q in (c[c["twos"]], c[~c["twos"]]))
    return out


def method(o, n):
    """How it's made, and what the testing found: the story behind the ranking."""
    c, i, t = o["check"], {(x["what"], x["band"]): x for x in o["injuries"]}, o["toronto"]
    in100 = lambda x, k="hurt": f"{100 * x[k] / max(x['players' if k == 'hurt' else 'games'], 1):.0f} in 100"
    low, high = i.get(("past", "under 5%")), i.get(("past", "over 40%"))
    lo2, hi2 = i.get(("this", "under 5%")), i.get(("this", "over 40%"))
    out = [
        {"title": "Ask what wins a series", "text": f"We took all {c['series']} playoff series since 1997 and called each postseason using only the ones before it, going back to 1985. "
                                                    "An idea counts only if it makes those calls better."},
        {"title": "What counts in any era", "text": f"Four things: scoring margin, with every blowout counted as {BLOWOUT} points; record; how much better a team is with its best three all playing; "
                                                    "and the honors its rotation has won: a recent MVP, a recent Finals MVP, and each recent All-NBA or All-Defensive player, from earlier seasons only. Running up the score says little about April. How much each one counts comes from "
                                                    "past seasons at this same date, because a record means less in December than in April."}]
    if o.get("profile"):
        m = o["profile"]["mvp"]
        out.append({"title": "Why honors", "text":
                    f"Since 1985, top-five teams by record with a former MVP in the rotation won {m['with'][0]} titles in {m['with'][1]} tries. The ones without won {m['without'][0]} in {m['without'][1]}. "
                    "Some of that is just that they were better teams, but honors still improved the calls once margin and record were known, at Christmas, in February and in April. "
                    "Most of the gain comes from postseasons before 2006. With honors in, playoff minutes added almost nothing, so they no longer count."})
        e, rows = o["profile"]["eras"], {r["id"]: r["top"] for r in o["profile"]["rows"]}
        out.append({"title": "What champions have lately", "text":
                    f"Of the last {e[2]['champions']} champions, {rows['p3'][2]} were in the top ten in three-point accuracy, against {rows['p3'][3]} of the {e[3]['champions']} before them. "
                    f"Taking a lot of threes is another matter: {rows['threes'][2]} of the {e[2]['champions']} were in the top ten. "
                    "We tried letting 18 style stats like these move the ranking, with weights from only the last 5, 10 or 15 years. Only one looked promising, holding opponents to a low percentage on twos, "
                    "and random numbers did as well too often to trust it yet. So style stats are shown for each team, but they don't count."})
    if t:
        out.append({"title": "The 2018-19 Raptors", "text":
                    f"They weren't weak in the regular season: {t['record']}, {A._nth(t['record_rank'])} in the league, and {A._nth(t['margin'])} in scoring margin. What stood out was "
                    f"playoff experience, {A._nth(t['tested'])} in the league. Resting Kawhi Leonard cost them little: {t['with']} with him, {t['without']} without. "
                    f"Our ranking had them {A._nth(t['ours'])} at the end of the season, so numbers alone didn't pick them. They also needed a Game 7 buzzer-beater against the 76ers, "
                    "and a Finals opponent missing Kevin Durant for most of the series."})
    if low and high and lo2 and hi2:
        out.append({"title": "Who gets hurt in April", "text":
                    f"Missed games predict missed games. Of regulars who were healthy at the end of the season, {in100(lo2)} missed at least a fifth of the playoffs if they'd missed under 5% of "
                    f"the season, and {in100(hi2)} if they'd missed over 40%. The three seasons before say the same: {in100(low)} against {in100(high)}. Age and heavy minutes said little. "
                    "A player is flagged at a quarter of his games over three seasons, or two in five this season. The flag doesn't move the ranking."})
    out.append({"title": "Out for the season", "text":
                "A player who isn't due back before the playoffs does move it. His honors no longer count, and his team's margin and record come down by what teams have lost without a player that good. "
                "For players who missed a whole postseason, doing this made our calls since 1997 better. Return dates come from ESPN's injury report. Anyone due back in time changes nothing, and neither does "
                "someone who hasn't played this season, since his team's results already come without him."})
    out.append({"title": "Living by the three", "text":
                f"Taking a lot of threes didn't hurt a team's chances. In the playoffs since 2013, the teams that shot the most had a cold night {in100(n['most'], 'cold')} times; "
                f"the teams that shot the fewest, {in100(n['fewest'], 'cold')}. A cold night is hard on anyone: the high-volume teams won {in100(n['most'] | {'games': n['most']['cold']}, 'won')} of theirs. "
                f"The way out is inside the arc. When they made twos at their usual rate or better, they still won {in100(n['made_twos'], 'won')}; when they didn't, {in100(n['missed_twos'], 'won')}. "
                "Each team's record on cold nights this season is beside its rank."})
    out.append({"title": "The number", "text": "50 is an average team at this point of the season since 1985, and most teams fall between 30 and 70. It combines only the four things that count; the other metrics are there to compare."})
    out.append({"title": "What didn't count", "text": "Playoff experience, star power, age, depth, continuity, close games, last year's playoff run, a hot finish, games missed in the regular season, three-point volume and results on cold nights. Most are already in the four above."})
    ch = o["champions"]
    out.append({"title": "How good is it?", "text": f"A little better than the standings. At this point in {ch['seasons']} past seasons the eventual champion was in its top three {ch['ours']} times, "
                                                    f"against {ch['record']} by record and {ch['margin']} by scoring margin. With the full season to go on, it called {c['right']} of {c['series']} series, "
                                                    f"against {c['standings']} by record and {c['plain']} by margin. Its edge is in the series more than the title: "
                                                    "by April, the best record finds the champion about as often. "
                                                    "It can't see trades still to come, matchups or luck."})
    return out


def at_this_point(conn, data, ratings, md):
    """Every past season's teams as they stood on this date, leaving out seasons
    that had barely begun by then (lockouts, 2020-21)."""
    y = int(CURRENT_SEASON[:4])
    p = A.table(conn, FIRST, y - 1, md)
    t = teams(data, dict(zip(zip(p["y"], p["player_id"]), ratings(p)[0])), range(FIRST, y), md)
    played = (t["w"] + t["l"]).groupby(t["y"]).transform("median")
    return t[played >= 15].reset_index(drop=True)


def _won(conn):
    return {int(a[:4]): b for a, b in conn.execute("SELECT season, team FROM champions")}


def champions(conn, early, s):
    """At this date in past seasons: how often the eventual champion was in the
    top three by our ranking, by record and by margin, and its average place.
    Each season is ranked from only the ones before it."""
    won, places = _won(conn), {"ours": [], "record": [], "margin": []}
    for k, t in early[early["y"] >= CALLED].groupby("y"):
        if won.get(k) not in set(t["team"]):
            continue
        w = learn(early[early["y"] < k], s[s["y"] < k])
        for name, col in (("ours", rate(t, w)), ("record", t["wp"]), ("margin", t["net"])):
            places[name].append(int(col.rank(ascending=False, method="min")[t["team"] == won[k]].iloc[0]))
    return {"seasons": len(places["ours"]), **{k: sum(x <= 3 for x in v) for k, v in places.items()},
            "place": {k: round(float(np.mean(v)), 1) if v else None for k, v in places.items()}}


STYLE = [("p2", "Two-point accuracy"), ("p3", "Three-point accuracy"), ("threes", "Share of shots from three"),
         ("o2p", "Holding down opponents' twos"), ("honors", "Recent honors"), ("tested", "Playoff experience")]


def profile(conn, t):
    """How many champions were in the league's top ten at each thing, by era:
    the last 5, 10 and 15 seasons, and every one before those."""
    won = _won(conn)
    is_champ = np.array([won.get(y) == k for y, k in zip(t["y"], t["team"])])
    years = sorted(t["y"][is_champ])
    if len(years) < 20:
        return None
    eras = [("Last 5", set(years[-5:])), ("Last 10", set(years[-10:])), ("Last 15", set(years[-15:])), (f"{years[0] + 1} to {years[-16] + 1}", set(years[:-15]))]
    rows = []
    for col, name in STYLE:
        top = (t.groupby("y")[col].rank(ascending=False, method="min") <= 10)[is_champ]
        y = t["y"][is_champ]
        rows.append({"id": col, "name": name, "top": [int(top[y.isin(e)].sum()) for _, e in eras]})
    contenders = t["wp"].groupby(t["y"]).rank(ascending=False, method="min") <= 5
    mvp = {k: [int((is_champ & contenders & (t["had_mvp"] == v)).sum()), int((contenders & (t["had_mvp"] == v)).sum())] for k, v in (("with", True), ("without", False))}
    return {"mvp": mvp, "eras": [{"name": n, "champions": len(e)} for n, e in eras], "rows": rows}
