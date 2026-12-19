"""Team background: what each team is good and bad at this season, and which
of those decides its games.

From this season's box scores, game by game, each team's four factors on both
ends (Dean Oliver: effective FG%, turnover rate, offensive rebounding %, free
throws per shot) plus three-point shooting. Then:

- ranks: where the team stands among the 30 (1 = best)
- does it decide their games: the team's record when it wins that battle in a
  game (out-shoots, out-rebounds on the offensive glass, turns it over less,
  gets to the line more) and when it loses it
- why they lose: for each battle, how much more often they lose it in their
  losses than in their wins; the biggest gap is what their losses come down to
- league-wide, the same records across every team, so a team's split can be
  read against how much that battle usually matters

Used by team questions ("what do the Lakers struggle with?", "why do the
Lakers lose?"), the game previews and the trade breakdowns.
"""

import pandas as pd

from engine.vocab import CURRENT_SEASON

STATS = ["fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "tov", "pts"]
# battle: (label, how to say winning it, higher is better for the team)
BATTLES = {
    "efg": ("shooting", "out-shoot opponents", True),
    "tov": ("turnovers", "turn it over less", False),
    # in one game, winning the offensive glass and the defensive glass are the
    # same thing (each team's misses are the other's rebounds), so one battle
    "orb": ("rebounding", "win the glass", True),
    "ftr": ("free throws", "get to the line more", True),
    "fg3": ("three-point shooting", "make a higher share of threes", True),
}


def game_factors(conn, season=CURRENT_SEASON):
    """One row per team-game: the team's and the opponent's factors, the result."""
    g = pd.read_sql(f"SELECT game_id, matchup, wl, {', '.join(STATS)} FROM games WHERE season_id = ?",
                    conn, params=[f"2{season[:4]}"])
    if g.empty:
        return pd.DataFrame()
    g["team"] = g["matchup"].str[:3]
    for c in STATS:
        g[c] = pd.to_numeric(g[c], errors="coerce").fillna(0)
    per = g.groupby(["game_id", "team"]).agg(**{c: (c, "sum") for c in STATS}, wl=("wl", "first")).reset_index()
    opp = per.rename(columns={"team": "opp", "wl": "owl", **{c: f"o_{c}" for c in STATS}})
    d = per.merge(opp, on="game_id")
    d = d[(d["team"] != d["opp"]) & d["wl"].isin(["W", "L"])].copy()   # finished games only
    d["win"] = d["wl"] == "W"

    def f(p, o):
        return {
            "efg": (d[f"{p}fgm"] + 0.5 * d[f"{p}fg3m"]) / d[f"{p}fga"],
            "tov": d[f"{p}tov"] / (d[f"{p}fga"] + 0.44 * d[f"{p}fta"] + d[f"{p}tov"]),
            "orb": d[f"{p}oreb"] / (d[f"{p}oreb"] + d[f"{o}dreb"]),
            "ftr": d[f"{p}ftm"] / d[f"{p}fga"],
            "fg3": d[f"{p}fg3m"] / d[f"{p}fg3a"].where(d[f"{p}fg3a"] > 0),
        }
    # the rates below take the raw stats' names ("tov"): keep the counts too
    d["tov_n"], d["o_tov_n"] = d["tov"], d["o_tov"]
    for k, v in f("", "o_").items():
        d[k] = v
    for k, v in f("o_", "").items():
        d[f"o_{k}"] = v
    for k, (_, _, up) in BATTLES.items():
        diff = d[k] - d[f"o_{k}"]
        d[f"won_{k}"] = diff > 0 if up else diff < 0
    return d


def _record(df):
    w = int(df["win"].sum())
    return w, len(df) - w


def league_battles(d):
    """{battle: win % of teams that win it} across the league this season."""
    return {k: float(d.loc[d[f"won_{k}"], "win"].mean()) for k in BATTLES}


def league_gaps(d):
    """{battle: how much more often teams lose it in losses than in wins},
    across the league: the usual weight of each battle."""
    w, l = d[d["win"]], d[~d["win"]]
    return {k: float((~l[f"won_{k}"]).mean() - (~w[f"won_{k}"]).mean()) for k in BATTLES}


def team_report(conn, team, d=None):
    """{"team", "strengths", "weaknesses", "battles": [...], "why": battle}"""
    from engine import preview as PV
    d = game_factors(conn) if d is None else d
    prof = PV.team_profiles(conn)
    if d.empty or team not in prof.index:
        return None
    mine = d[d["team"] == team]
    league = league_battles(d)
    usual = league_gaps(d)
    wins, losses = mine[mine["win"]], mine[~mine["win"]]
    battles = []
    for k, (label, phrase, up) in BATTLES.items():
        won = mine[mine[f"won_{k}"]]
        lost = mine[~mine[f"won_{k}"]]
        lost_in_losses = float((~losses[f"won_{k}"]).mean()) if len(losses) else None
        lost_in_wins = float((~wins[f"won_{k}"]).mean()) if len(wins) else None
        battles.append({
            "key": k, "label": label, "phrase": phrase,
            "won": _record(won), "lost": _record(lost),
            "win_pct_won": float(won["win"].mean()) if len(won) else None,
            "win_pct_lost": float(lost["win"].mean()) if len(lost) else None,
            "lost_in_losses": lost_in_losses, "lost_in_wins": lost_in_wins,
            "gap": None if lost_in_losses is None or lost_in_wins is None else lost_in_losses - lost_in_wins,
            "league_win_pct": league[k],
            "beyond_usual": None if lost_in_losses is None or lost_in_wins is None
                            else (lost_in_losses - lost_in_wins) - usual[k],
        })
    # ranks: offense and defense for the four factors, three-point % from the games
    p = prof.loc[team]
    ranks = {
        "shooting": int(p["off_efg_rank"]), "shooting defense": int(p["def_efg_rank"]),
        "ball security": int(p["off_tov_pct_rank"]), "forcing turnovers": int(p["def_tov_pct_rank"]),
        "offensive rebounding": int(p["off_orb_pct_rank"]), "defensive rebounding": int(p["def_orb_pct_rank"]),
        "getting to the line": int(p["off_ft_rate_rank"]), "keeping opponents off the line": int(p["def_ft_rate_rank"]),
    }
    t3 = d.groupby("team").apply(lambda x: x["fg3m"].sum() / x["fg3a"].sum(), include_groups=False)
    ranks["three-point shooting"] = int(t3.rank(ascending=False, method="min")[team])
    strengths = sorted([(k, r) for k, r in ranks.items() if r <= 6], key=lambda kv: kv[1])
    weaknesses = sorted([(k, r) for k, r in ranks.items() if r >= 25], key=lambda kv: -kv[1])
    rated = [b for b in battles if b["gap"] is not None]
    why = max(rated, key=lambda b: b["gap"]) if rated and len(losses) >= 3 else None
    # what matters more for them than for most teams (and doesn't matter much)
    distinct = max(rated, key=lambda b: b["beyond_usual"]) if rated and len(losses) >= 3 else None
    if distinct is not None and (distinct is why or distinct["beyond_usual"] < 0.1):
        distinct = None
    shrug = [b for b in rated if b["win_pct_lost"] is not None and b["win_pct_won"] is not None
             and b["win_pct_lost"] >= b["win_pct_won"] and sum(b["lost"]) >= 5]
    return {"team": team, "record": _record(mine), "ranks": ranks, "strengths": strengths,
            "weaknesses": weaknesses, "battles": battles, "why": why, "distinct": distinct,
            "shrug": shrug}


def battle(report, key):
    return next((b for b in report["battles"] if b["key"] == key), None) if report else None


def record_text(b):
    """'12-2 when they win the offensive glass, 7-8 when they don't'"""
    (w1, l1), (w2, l2) = b["won"], b["lost"]
    return f"{w1}-{l1} when they {b['phrase']}, {w2}-{l2} when they don't"


PLURAL = {"turnovers", "free throws"}


def verb(label, singular, plural):
    return plural if label in PLURAL else singular


# the trade breakdown's and previews' factors -> the battle that tests them
FACTOR_BATTLE = {"off_efg": "efg", "def_efg": "efg", "efg": "efg", "off_tov_pct": "tov", "def_tov_pct": "tov",
                 "tov_pct": "tov", "off_orb_pct": "orb", "def_orb_pct": "orb", "orb_pct": "orb",
                 "off_ft_rate": "ftr", "ft_rate": "ftr", "off_3p": "fg3"}


# ---------------------------------------------------------------- what each factor is worth in points

FACTOR_NAMES = {"efg": "Shooting", "tov": "Turnovers", "orb": "Rebounding", "ftr": "Free throws"}


def point_values(d, team):
    """Each of the four factors in points a game against a league-average team,
    offense and defense together (from a team-game frame, game_factors):

    - shooting: effective FG% above average x field-goal attempts x 2
    - turnovers: turnover rate below average x plays x the league's points a play
    - rebounding: offensive-rebound rate above average x rebound chances x the
      league's points a play (each extra offensive rebound is another try)
    - free throws: free throws made per shot above average x shots

    Defense is the same from the opponents' side, with the sign flipped. The
    four add up to roughly the team's actual point margin."""
    lg = d.sum(numeric_only=True)
    plays = lambda s, p="": s[f"{p}fga"] + 0.44 * s[f"{p}fta"] + s[f"{p}tov_n"]
    lg_efg = (lg["fgm"] + 0.5 * lg["fg3m"]) / lg["fga"]
    lg_tov = lg["tov_n"] / plays(lg)
    lg_orb = lg["oreb"] / (lg["oreb"] + lg["o_dreb"])
    lg_ftr = lg["ftm"] / lg["fga"]
    lg_ppp = lg["pts"] / (plays(lg) - lg["tov_n"])       # points a play that isn't a turnover
    mine = d[d["team"] == team]
    n = len(mine)
    if not n:
        return None
    t = mine.sum(numeric_only=True)

    def side(p, o):
        efg = (t[f"{p}fgm"] + 0.5 * t[f"{p}fg3m"]) / t[f"{p}fga"]
        tov = t[f"{p}tov_n"] / plays(t, p)
        orb = t[f"{p}oreb"] / (t[f"{p}oreb"] + t[f"{o}dreb"])
        ftr = t[f"{p}ftm"] / t[f"{p}fga"]
        return {"efg": (efg - lg_efg) * t[f"{p}fga"] * 2 / n,
                "tov": (lg_tov - tov) * plays(t, p) * lg_ppp / n,
                "orb": (orb - lg_orb) * (t[f"{p}oreb"] + t[f"{o}dreb"]) * lg_ppp / n,
                "ftr": (ftr - lg_ftr) * t[f"{p}fga"] / n}
    off, de = side("", "o_"), side("o_", "")
    out = {k: {"offense": off[k], "defense": -de[k], "total": off[k] - de[k]} for k in FACTOR_NAMES}
    margin = (t["pts"] - t["o_pts"]) / n
    return {"factors": out, "margin": margin, "explained": sum(v["total"] for v in out.values()), "games": n,
            "record": (int(mine["win"].sum()), int((~mine["win"]).sum()))}
