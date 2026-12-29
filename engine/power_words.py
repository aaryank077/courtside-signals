"""The power rankings in words, worked out each week from the model's own parts.

    reasons(...)    one sentence a team: why it's as high, or as low, as it is
    tier_lines(...) what each tier means, from where it falls and how many share it

A sentence only names what actually moved the team's number (`parts`), the biggest
first. It says "ahead of" or "behind" its record when the two are FAR places apart.
"""

import pandas as pd

from engine import playoff_model as M

FAR = 4                 # places between the ranking and the standings before a sentence mentions it
MATTERS = 0.07          # of the score: less than this isn't worth naming
GROUPS = {"record": ["wp"], "margin": ["capped", "net", "adj"], "past": ["memory"], "tested": ["tested"], "honors": ["honors"], "stars": ["stars"],
          "defense": ["defense", "o2p"], "shooting": ["shooting", "p2", "p3"]}
PLACES = {1: "best", 2: "second-best", 3: "third-best", 4: "fourth-best", 5: "fifth-best"}


def parts(t, m):
    """What each group adds to or takes from every team's score, against the average team this week."""
    r = (t[M.RESULTS] - t[M.RESULTS].mean()) * m["results"] / m["scale"][0] * m["gap"]
    q = (t[M.SPREAD] - t[M.SPREAD].mean()) / m["sd"] * m["quality"] / m["scale"][1] * m["gap"]
    return pd.DataFrame({g: sum((x[c] for x in (r, q) for c in cols if c in x), pd.Series(0.0, index=t.index)) for g, cols in GROUPS.items()}).set_axis(t["team"])


CAUSES = {"record": "Record", "margin": "Scoring margin", "injuries": "Out for the season", "full": "At full strength", "form": "Last 20 games", "past": "Playoff rating",
          "tested": "Playoff experience", "honors": "Award winners", "stars": "Star play", "defense": "Defense", "shooting": "Shooting", "other": "Everything else"}


def causes(t, m, step):
    """{team: {cause: points}}: every team's strength against this week's average team, split
    into what it comes from. step: points of strength for one point of score. The causes add
    up to the whole gap, so the change in each from one week to the next adds up to the move."""
    x = parts(t, m)
    more = {"full": ["whole", "missed"], "form": ["form"]}
    r = (t[M.RESULTS] - t[M.RESULTS].mean()) * m["results"] / m["scale"][0] * m["gap"]
    q = (t[M.SPREAD] - t[M.SPREAD].mean()) / m["sd"] * m["quality"] / m["scale"][1] * m["gap"]
    for name, cols in more.items():
        x[name] = sum(f[c] for f in (r, q) for c in cols if c in f).to_numpy()
    center = lambda v: v - v.mean()
    before, after = center(M.score(t, m)), center(M.score(M.without(t), m))
    x["other"] = before - x.sum(axis=1).to_numpy()
    x["injuries"] = after - before
    return {team: {k: round(float(v) * step, 2) for k, v in row.items()} for team, row in x.iterrows()}


def _record(rec):
    return f"{'an' if rec.split('-')[0] in ('8', '11', '18') else 'a'} {rec} record"


def _place(rank, what):
    return f"the league's {PLACES[rank]} {what}" if rank in PLACES else f"a top-10 {what}" if rank <= 10 else None


def _good(g, x):
    if g == "record":
        return _record(x["rec"])
    if g == "margin":
        return _place(x["margin_rank"], "scoring margin") or (f"outscoring teams by {x['net']:.1f} a game" if x["net"] >= 0.1 else None)
    if g == "past":
        return "last season's title" if x["title"] else ("last season's run to the Finals" if x["finals"] else "strong playoff runs in recent years" if x["rounds"] >= 3
                                                             else "playoff wins in recent years" if x["rounds"] else "strong play over the last few seasons")
    if g == "tested":
        return "plenty of playoff experience"
    if g == "honors":
        return "a rotation with recent award winners"
    if g == "stars":
        return f"{x['star']}'s season"
    return _place(x[f"{g}_rank"], g)


def _bad(g, x):
    if g == "record":
        return _record(x["rec"])
    if g == "margin":
        return ("the league's worst scoring margin" if x["margin_rank"] == 30 else "a bottom-five scoring margin" if x["margin_rank"] >= 26
                else f"being outscored by {-x['net']:.1f} a game" if x["net"] <= -0.1 else "a thin scoring margin")
    if g == "past":
        # the rating follows regular seasons too, so the words check what they did in the playoffs
        return "a slide since their last playoff run" if x["rounds"] else "no playoff series won in three years"
    if g == "tested":
        return "little playoff experience"
    if g == "honors":
        return "few recent award winners"
    if g == "stars":
        return "no standout season from a star"
    return f"a bottom-five {g}" if x[f"{g}_rank"] >= 26 and g == "defense" else "bottom-five shooting" if x[f"{g}_rank"] >= 26 else None


def _and(words):
    return " and ".join(words) if len(words) < 3 else ", ".join(words[:-1]) + " and " + words[-1]


def sentence(p, x):
    """One team: p, its parts; x, the facts to put them in words."""
    def named(sign, skip=(), n=2, least=MATTERS):
        out, used = [], set(skip)
        if sign < 0 and x["lost"]:                      # the clearest reason there is
            out.append(f"losing {x['lost']} for the season")
        for g, v in p.sort_values(ascending=sign < 0).items():
            if v * sign < least or g in used or len(out) == n:
                continue
            word = (_good if sign > 0 else _bad)(g, x)
            if word:
                out.append(word)
                used |= {g} | ({"past", "tested"} if g in ("past", "tested") else set())      # the same story twice
        return out
    gap = x["record_rank"] - x["rank"]
    if gap >= FAR:
        why = named(1, skip=("record",)) or named(1, skip=("record",), least=MATTERS / 2)
        if why:
            return f"Ahead of their {x['rec']} record, thanks to {_and(why)}."
    if gap <= -FAR:
        why = named(-1, skip=("record",)) or named(-1, skip=("record",), least=MATTERS / 2)
        if why:
            return f"Behind their {x['rec']} record because of {_and(why)}."
    up, down, turn = named(1, n=3), named(-1, n=3), x["rank"] % 3         # so a list of them doesn't read like a form
    if up and p.sum() > 0:
        return f"{('Built on', 'Lifted by', 'Up here because of')[turn]} {_and(up)}" + (f", despite {down[0]}." if down else ".")
    if down and p.sum() < 0:
        return f"{('Held back by', 'Weighed down by', 'Down here because of')[turn]} {_and(down)}" + (f", with {up[0]} the bright spot." if up else ".")
    return f"Close to average across the board at {x['rec']}."


def reasons(t, m, finals=(None, None), rounds=None):
    """{team: sentence} for a ranked table (best first). finals: last season's champion
    and runner-up. rounds: {team: playoff series won in the last three seasons}."""
    lost = t["loss"] > 0 if "loss" in t else pd.Series(False, index=t.index)
    t = M.without(t)
    rank = lambda c: t[c].rank(ascending=False, method="min").astype(int)
    by = {"record_rank": rank("wp"), "margin_rank": rank("net"), "defense_rank": rank("defense"), "shooting_rank": rank("shooting")}
    p = parts(t, m)
    return {r["team"]: sentence(p.loc[r["team"]], {**{k: int(v[i]) for k, v in by.items()}, "rank": n, "rec": f"{r['w']}-{r['l']}", "net": float(r["net"]),
                                                   "title": r["team"] == finals[0], "finals": r["team"] == finals[1], "rounds": (rounds or {}).get(r["team"], 0), "star": r["together"][0] if len(r["together"]) else "",
                                                   "lost": r["gone"][0] if lost[i] and len(r["gone"]) else None})
            for n, (i, r) in enumerate(t.iterrows(), 1)}


def tier_lines(tiers):
    """One line for each tier: tiers is the tier number of every team, best first.

    Sixteen teams make the playoffs, eight reach the conference semifinals and twenty
    at least the play-in, so a tier is read by the places it covers and how many share it."""
    out, n = [], len(tiers)
    for k in sorted(set(tiers)):
        first, last = tiers.index(k) + 1, n - tiers[::-1].index(k)
        size = last - first + 1
        if first == 1:
            line = ("The team to beat" if size == 1 else "The two to beat" if size == 2 else "The title favorites" if size <= 4
                    else "A crowded title race" if size <= 8 else "Wide open: nobody has pulled away yet")
        elif last == n:
            line = "Already building for next season" if first > 20 else "Still looking for a way into the race"
        elif first <= 8:
            line = ("Built for a run to the conference finals" if last <= 8 else "Good bets for the conference semifinals, maybe more" if last <= 12
                    else "You'll see some of these in the conference semifinals, maybe even the Finals")
        elif first <= 16:
            line = "Playoff teams looking to steal a round" if last <= 16 else "Somewhere between a playoff spot and the play-in"
        elif first <= 21:
            line = "Fighting for the play-in"
        else:
            line = "Need a big run to reach the play-in"
        if line in out:
            line = "A step behind the tier above"
        out.append(line)
    return out
