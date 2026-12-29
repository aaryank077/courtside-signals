"""Power rankings built for the playoffs, not the standings.

The model that ranks them is in engine/playoff_model.py; it took over from the
one described next in December 2026, which is still worked out and logged each
week beside it. This file measures the teams, tests the calls and explains them.

The first model had two layers. One moved the ranking; the other is there to read.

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

import json

import numpy as np
import pandas as pd

from engine import award_race as A, playoff_model as M, power_words as W
from engine.vocab import CURRENT_SEASON

FIRST = 1984            # the first season learned from
CALLED = 1996           # the first postseason called in a test, from the ones before it
HURT_FIRST = 1996       # the first season of the injury history
USES = ["capped", "wp", "whole", "honors"]
# what the page shows: broad groups, ranked only. They mix things that move the
# number with things that don't, and the page doesn't say which
CATEGORIES = [("Results", ["capped", "wp"]), ("Star power", ["honors", "stars"]), ("Playoff experience", ["tested"]),
              ("Health", ["health", "whole"]), ("Shooting", ["shooting"]), ("Defense", ["defense"])]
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
    t = pd.read_sql("SELECT CAST(substr(season, 1, 4) AS INTEGER) AS y, game_id, game_date, team, team_id, substr(matchup, -3) AS opp, matchup NOT LIKE '%@%' AS home, "
                    "wl, plus_minus AS margin FROM team_games "
                    "WHERE season >= ? AND wl IS NOT NULL", conn, params=[_label(first - 3)])
    t["date"], t["home"] = pd.to_datetime(t.pop("game_date")), t["home"].astype(bool)
    p = pd.read_sql("SELECT CAST(substr(season_id, 2) AS INTEGER) AS y, game_id, player_id, substr(matchup, 1, 3) AS team, "
                    "substr(matchup, -3) AS opp, matchup NOT LIKE '%@%' AS home, game_date, wl, min, pts FROM playoff_games WHERE season_id >= ?", conn,
                    params=[f"4{first - YEARS_BACK}"])
    p["date"], p["home"] = pd.to_datetime(p["game_date"], format="mixed"), p["home"].astype(bool)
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


def teams(data, impact, years, day=None, out=frozenset(), memory=None):
    """One row per team-season as of `day`: the margin and what the ranking adds
    to it. out: ids of players who won't be back, left out of the rotation, with
    what losing them costs in `loss` (see `rate`). memory: M.memory's ratings."""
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
        against_whom = M.opponents(ty) if len(ty) else {}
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
            efg = lambda x: float((x["fgm"] + 0.5 * x["fg3m"]) / max(x["fga"], 1))
            twos = lambda x: float((x["fgm"] - x["fg3m"]) / max(x["fga"] - x["fg3a"], 1))
            usual = shots["fg3m"].sum() / max(shots["fg3a"].sum(), 1)
            cold = tg[tg["game_id"].isin(shots[shots["fg3m"] / shots["fg3a"].clip(lower=1) < usual - COLD].index)]
            five = p.nlargest(5, "total")
            old = now.nlargest(6, "mpg")
            rotation = now.nlargest(8, "mpg")
            rotation = rotation[rotation["mpg"] >= ROTATION]["player_id"]
            won = data.get("awards", {})
            rows.append({"adj": against_whom[team], "memory": (memory or {}).get((y, team, day), 0.0),
                         "y": y, "team": team, "w": int((tg["wl"] == "W").sum()), "l": int((tg["wl"] == "L").sum()), "net": net,
                         "capped": tg["margin"].clip(-BLOWOUT, BLOWOUT).mean(), "seed": season[team], "loss": loss, "gone": list(gone.sort_values("impact", ascending=False)["name"]),
                         "p3": float(own["fg3m"] / max(own["fg3a"], 1)), "p2": twos(own), "o2p": -twos(against),
                         "shooting": efg(own), "defense": -efg(against),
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

WEEKS = "CREATE TABLE IF NOT EXISTS power_weeks (monday TEXT PRIMARY KEY, version INTEGER, body TEXT)"
ENOUGH = 25             # past seasons that had played enough by a date to learn from
WAIT = 3                # days to hold a Monday's ranking for a Sunday game that isn't in yet


def mondays(conn, today=None):
    """This season's Mondays with a ranking due, oldest first: each covers games
    through the day before. The latest waits until Sunday's games are all in."""
    y = int(CURRENT_SEASON[:4])
    today = pd.Timestamp(today or pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d"))
    g = pd.read_sql("SELECT game_date, team FROM team_games WHERE season = ? AND wl IS NOT NULL", conn, params=[_label(y)])
    if g.empty:
        return []
    g["date"] = pd.to_datetime(g["game_date"])
    out, monday = [], g["date"].min() + pd.Timedelta(days=7 - g["date"].min().weekday())
    while monday <= today:
        so_far = g[g["date"] < monday]
        if so_far.groupby("team").size().reindex(g["team"].unique(), fill_value=0).min() >= 10 and (so_far["date"] >= monday - pd.Timedelta(days=7)).any():
            out.append(monday)
        monday += pd.Timedelta(days=7)
    if out and (today - out[-1]).days < WAIT:
        try:
            late = conn.execute("SELECT COUNT(*) FROM schedule WHERE date_est < ? AND date_est >= ? AND status < 3 AND substr(game_id, 1, 3) = '002'",
                                (out[-1].strftime("%Y-%m-%d"), (out[-1] - pd.Timedelta(days=2)).strftime("%Y-%m-%d"))).fetchone()[0]
        except Exception:
            late = 0
        if late:
            out.pop()
    return [d.strftime("%Y-%m-%d") for d in out]


def build(conn, today=None):
    """The latest Monday's rankings with their reasons and flags, and every week's
    order so far (`weeks`, newest first). None too early or without the data.

    A week is worked out once and kept (power_weeks), so most days this only reads.
    A change to the model (M.VERSION) works the whole season out again."""
    have = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if not {"games", "team_games", "playoff_games", "advanced", "player_awards"} <= have:
        return None
    due = mondays(conn, today)
    conn.execute(WEEKS)
    kept = {m: json.loads(b) for m, b in conn.execute("SELECT monday, body FROM power_weeks WHERE version = ?", (M.VERSION,)) if m in due}
    todo = [m for m in due if m not in kept]
    # only the latest needs everything; if that one is kept, an older gap can still be filled
    if todo:
        for m, body in _weeks(conn, todo, due[-1]):
            kept[m] = body
            conn.execute("INSERT OR REPLACE INTO power_weeks VALUES (?, ?, ?)", (m, M.VERSION, json.dumps(body, default=lambda o: o.item())))
        conn.commit()
    done = [m for m in due if m in kept and kept[m]["teams"]]
    if not done or "method" not in kept[done[-1]]:
        return None
    before = {t["team"]: t["rank"] for t in kept[done[-2]]["teams"]} if len(done) > 1 else {}
    latest = kept[done[-1]]
    return {**latest, "monday": done[-1], "teams": [{**{k: v for k, v in t.items() if k != "causes"}, "was": before.get(t["team"])} for t in latest["teams"]],
            "weeks": [{"monday": m, "tiers": kept[m]["tiers"], "teams": [[t["team"], t["strength"], t["tier"], t["record"], t["reason"]] for t in kept[m]["teams"]]} for m in reversed(done)]}


def explain(conn, today=None):
    """What moved each team, for the editor's desk (engine/desk_room.py). Two things
    the page doesn't need: `causes` on every kept week that lacks them (the ranking
    itself isn't touched), and the ranking as it stands after last night's games,
    {"through", "teams", "tiers"}, which is returned. None if there's no ranking yet."""
    if build(conn, today) is None:
        return None
    kept = {m: json.loads(b) for m, b in conn.execute("SELECT monday, body FROM power_weeks WHERE version = ?", (M.VERSION,))}
    bare = [m for m, b in kept.items() if b["teams"] and "causes" not in b["teams"][0]]
    through = conn.execute("SELECT MAX(game_date) FROM team_games WHERE season = ? AND wl IS NOT NULL", (_label(int(CURRENT_SEASON[:4])),)).fetchone()[0]
    tomorrow = (pd.Timestamp(through) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    current = kept.get(tomorrow)
    now = None
    for m, body in _weeks(conn, [*bare, *([] if current else [tomorrow])], None, keep=False):
        if m == tomorrow and not current:
            now = body
            continue
        found = {t["team"]: t["causes"] for t in body["teams"]}
        old = kept[m]
        old["teams"] = [{**t, "causes": found.get(t["team"], {})} for t in old["teams"]]
        conn.execute("UPDATE power_weeks SET body = ? WHERE monday = ?", (json.dumps(old, default=lambda o: o.item()), m))
    conn.commit()
    now = now or kept.get(tomorrow)
    return {"through": pd.Timestamp(through).strftime("%Y-%m-%d"), "teams": now["teams"], "tiers": now["tiers"]} if now and now["teams"] else None


def _weeks(conn, todo, latest, keep=True):
    """(monday, body) for each Monday in `todo`: the ranking alone, and for `latest` everything on the page.
    keep: whether to add them to the record of what each model said (M.log)."""
    if not todo:
        return
    y = int(CURRENT_SEASON[:4])
    data = read(conn, FIRST)
    train = A.table(conn, A.FIRST, y - 1)
    ratings = A.fit_ratings(conn, train)
    if ratings is None:
        return

    def impact(p):
        return dict(zip(zip(p["y"], p["player_id"]), ratings(p)[0]))
    s = series(data)
    days = {m: pd.Timestamp(m) - pd.Timedelta(days=1) for m in todo}
    memory = M.memory(data, FIRST, [*(d.strftime("%m-%d") for d in days.values()), None])

    from engine.advanced import key
    from engine.injuries import out_for_playoffs
    lost = out_for_playoffs(conn, y, data["teams"]["date"].max())
    last = data["games"][data["games"]["y"] == y].groupby(["player_id", "player_name"])["date"].max().reset_index()
    last = last[last["player_name"].map(key).isin(lost)]
    names = champions_names(conn)
    try:
        from engine.christmas import finals
        june = finals(conn).get(_label(y - 1), (None, None))
    except Exception:
        june = (None, None)
    recent = s[(s["y"] >= y - 3) & (s["y"] < y)]
    rounds = pd.concat([recent[recent["won"]]["team"], recent[~recent["won"]]["opp"]]).value_counts().to_dict()
    for monday, day in days.items():
        md = day.strftime("%m-%d")
        early = at_this_point(conn, data, ratings, md, memory)
        if early["y"].nunique() < ENOUGH:
            yield monday, {"as_of": day.strftime("%Y-%m-%d"), "teams": []}      # noted, so it isn't tried again
            continue
        w, model = learn(early, s), M.fit(early, s)
        sure = M.trust(M.blind(early, s, y - 2 * M.TRUST_YEARS), y)
        # anyone who played after that day wasn't out yet
        out = set(last[last["date"] <= day]["player_id"])
        t = teams(data, impact(A.table(conn, y, y, md)), [y], md, out, memory)
        t = t.assign(score=M.score(M.without(t), model)).sort_values("score", ascending=False).reset_index(drop=True)
        # one number: 50 is an average team, and 10 points is one step (a standard
        # deviation) among every team since FIRST at this point of its season, less
        # when the playoffs have lately been hard to call
        usual = M.score(early, model)
        strength = lambda score: round(float(min(max(50 + 10 * sure * (score - usual.mean()) / usual.std(), 1), 99)), 1)
        tier = M.tiers(list(t["score"] * sure))
        if keep:
            M.log(conn, monday, {"current": dict(zip(t["team"], t["score"])), "previous": dict(zip(t["team"], rate(t, w))), "record": dict(zip(t["team"], t["wp"]))})
        why = W.reasons(t, model, june, rounds)
        causes = W.causes(t, model, 10 * sure / usual.std())
        rows = [{"rank": i + 1, "reason": why[r["team"]], "causes": causes[r["team"]], "team": r["team"], "name": names(r["team"]), "strength": strength(r["score"]), "tier": tier[i], "record": f"{r['w']}-{r['l']}"} for i, r in t.iterrows()]
        body = {"as_of": day.strftime("%Y-%m-%d"), "teams": rows, "tiers": W.tier_lines(tier)}
        yield monday, body if monday != latest else {**body, **_page(conn, data, t, rows, early, s, teams(data, impact(train), range(FIRST, y), memory=memory), day)}


def _page(conn, data, t, rows, early, s, whole_seasons, day):
    """What the page says beside the latest ranking: categories, flags, the model's record and the method."""
    y, share = int(CURRENT_SEASON[:4]), missed(data)
    called = M.blind(whole_seasons, s, CALLED - M.TRUST_YEARS)
    base, plain, standings = (tests(whole_seasons, s, [], c) for c in (USES, ["net"], ["wp"]))
    t["health"] = -t["missed"]
    place = lambda col: t[col].rank(ascending=False, method="min").astype(int)
    z = lambda c: (t[c] - t[c].mean()) / (t[c].std() or 1.0)
    groups = [(name, sum(z(c) for c in cols).rank(ascending=False, method="min").astype(int)) for name, cols in CATEGORIES]
    by_record, threes = place("wp"), place("threes")
    out = []
    for i, r in t.iterrows():
        ranks = [{"id": name.lower().replace(" ", "_"), "name": name, "rank": int(p[i])} for name, p in groups]
        best = sorted(ranks, key=lambda m: m["rank"])[:2]
        why = [f"{A._nth(m['rank'])} in {m['name'].lower()}" for m in best]
        out.append({**rows[i], "metrics": ranks, "gone": r["gone"], "record_rank": int(by_record[i]), "why": why,
                    "risk": [x for x in risk(r, share, data, y, day) if x["player"] not in r["gone"]],
                    "threes": {"rank": int(threes[i]), "w": r["cold_w"], "l": r["cold_l"]}})
    body = {"teams": out, "injuries": injuries(data, share),
            "check": {**M.record(called, CALLED), "before": round(base[1] * base[2]), "plain": round(plain[1] * plain[2]), "standings": round(standings[1] * standings[2])},
            "champions": champions(conn, early, s), "profile": profile(conn, whole_seasons),
            "toronto": toronto(conn, whole_seasons, M.fit(whole_seasons[whole_seasons["y"] < 2018], s[s["y"] < 2018]))}
    return {**body, "method": method(body, nights(conn))}


def champions_names(conn):
    from engine import champions as C
    names = C.team_names(conn)
    return lambda t: C.team_name(names, t, CURRENT_SEASON)


def toronto(conn, t, m):
    """The 2018-19 Raptors on every measure: a champion the standings had second."""
    q = t[t["y"] == 2018]
    if "TOR" not in set(q["team"]):
        return None
    q = q.assign(score=M.score(q, m))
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
                                                    "An idea moves the number only if it makes those calls better."},
        {"title": "What goes in", "text": "Results, star power, health, and what a team has done in recent playoffs. They matter in any era and for any style of play. How much each one counts "
                                          "changes through the season, because a record means less in December than in April. The categories are there to compare teams."},
        {"title": "A separate memory for the playoffs", "text": "Some teams are better in April than their record. So each one also carries a playoff rating, which moves slowly and mostly survives the summer. "
                                                               "The idea is Neil Paine's, from his [NBA forecast](https://neilpaine.substack.com/p/2026-27-nba-elo-forecast-and-player)."},
        {"title": "Tiers", "text": "Teams in the same tier are too close to call. The order inside one can change with a single week, so read the tier before the rank."},
        {"title": "Every Monday", "text": "The ranking is worked out once a week, from games through Sunday. Slide back to see any earlier week as this same model would have had it then."}]
    if o.get("profile"):
        m, e, rows = o["profile"]["mvp"], o["profile"]["eras"], {r["id"]: r["top"] for r in o["profile"]["rows"]}
        out.append({"title": "Stars win titles", "text":
                    f"Since 1985, top-five teams by record with a former MVP in the rotation won {m['with'][0]} titles in {m['with'][1]} tries. The ones without won {m['without'][0]} in {m['without'][1]}. "
                    "Some of that is just that they were better teams."})
        out.append({"title": "What champions have lately", "text":
                    f"Of the last {e[2]['champions']} champions, {rows['p3'][2]} were in the top ten in three-point accuracy, against {rows['p3'][3]} of the {e[3]['champions']} before them. "
                    f"Taking a lot of threes is another matter: {rows['threes'][2]} of the {e[2]['champions']} were in the top ten. "
                    "Playing styles come and go, and none of them predicted champions well enough to lean on."})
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
                "A player who isn't due back before the playoffs does lower his team's number, and the better he is, the more it drops. Return dates come from ESPN's injury report. "
                "Anyone due back in time changes nothing, and neither does someone who hasn't played this season, since his team's results already come without him."})
    out.append({"title": "Living by the three", "text":
                f"Taking a lot of threes didn't hurt a team's chances. In the playoffs since 2013, the teams that shot the most had a cold night {in100(n['most'], 'cold')} times; "
                f"the teams that shot the fewest, {in100(n['fewest'], 'cold')}. A cold night is hard on anyone: the high-volume teams won {in100(n['most'] | {'games': n['most']['cold']}, 'won')} of theirs. "
                f"The way out is inside the arc. When they made twos at their usual rate or better, they still won {in100(n['made_twos'], 'won')}; when they didn't, {in100(n['missed_twos'], 'won')}."})
    out.append({"title": "The number", "text": "50 is an average team at this point of the season since 1985, and most teams fall between 40 and 60. "
                                                    "When recent playoffs have been full of surprises, the gaps between teams shrink."})
    ch = o["champions"]
    out.append({"title": "How good is it?", "text": f"Better than the standings, not by a lot. At this point in {ch['seasons']} past seasons the eventual champion was in its top three {ch['ours']} times, "
                                                    f"against {ch['record']} by record and {ch['margin']} by scoring margin. With the full season to go on, it called {c['right']} of {c['series']} series, "
                                                    f"against {c['standings']} by record and {c['plain']} by margin."})
    late = c["lately"]
    out.append({"title": "What to doubt", "text": f"The playoffs have become harder to call: {late['right']} of {late['series']} over the last ten years. We also tried dozens of models on these same series, and the best "
                                                  "of many always looks a little better than it is. So each week's rankings are saved, along with our old model's and the standings', to compare after playoffs "
                                                  "none of them has seen. It can't see trades still to come, matchups or luck."})
    return out


def at_this_point(conn, data, ratings, md, memory=None):
    """Every past season's teams as they stood on this date, leaving out seasons
    that had barely begun by then (lockouts, 2020-21). Home court in a series goes
    by the records that day: the final ones weren't known."""
    y = int(CURRENT_SEASON[:4])
    p = A.table(conn, FIRST, y - 1, md)
    t = teams(data, dict(zip(zip(p["y"], p["player_id"]), ratings(p)[0])), range(FIRST, y), md, memory=memory).drop(columns="seed")
    played = (t["w"] + t["l"]).groupby(t["y"]).transform("median")
    return t[played >= 10].reset_index(drop=True)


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
        m = M.fit(early[early["y"] < k], s[s["y"] < k])
        for name, col in (("ours", pd.Series(M.score(t, m), index=t.index)), ("record", t["wp"]), ("margin", t["net"])):
            places[name].append(int(col.rank(ascending=False, method="min")[t["team"] == won[k]].iloc[0]))
    return {"seasons": len(places["ours"]), **{k: sum(x <= 3 for x in v) for k, v in places.items()},
            "place": {k: round(float(np.mean(v)), 1) if v else None for k, v in places.items()}}


STYLE = [("p2", "Two-point accuracy"), ("p3", "Three-point accuracy"), ("threes", "Share of shots from three"),
         ("o2p", "Holding down opponents' twos"), ("stars", "Star power"), ("tested", "Playoff experience")]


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
