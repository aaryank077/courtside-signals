"""Season wins and award rankings, on made-up seasons. Offline.

    venv/bin/python tests/test_season.py
"""

import os
import re
import sys
from pathlib import Path

os.environ["COURTSIDE_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from engine import award_race as A, season_wins as W  # noqa: E402
from engine.vocab import CURRENT_SEASON  # noqa: E402

FIT = {"noise": 12.0, "home": 2.5, "carry": 0.6, "spread": 3.5}


def _log(team, results, margin=10):
    return [{"team_id": team, "game_id": f"{team}{i}", "wl": r, "plus_minus": margin if r == "W" else -margin} for i, r in enumerate(results)]


def test_ratings_lean_on_last_season_early():
    few, many = pd.DataFrame(_log(1, "WWW")), pd.DataFrame(_log(1, "W" * 60))
    last = {1: 0.0}
    assert 0 < W.rate(few, last, FIT)[1][0] < 4 < W.rate(many, last, FIT)[1][0] < 10
    assert W.rate(few, last, FIT)[1][1] > W.rate(many, last, FIT)[1][1]          # surer with more games


def test_wins_add_up():
    so_far = pd.DataFrame(_log(1, "WWW") + _log(2, "LLL"))
    out = W.simulate(so_far, [(1, 2), (2, 1)], {1: (8.0, 1.0), 2: (-8.0, 1.0)}, FIT, sims=2000)
    assert (out[1] + out[2] == 3 + 2).all()                 # each game left has one winner
    assert out[1].mean() > 4.4 and out[1].min() >= 3
    assert (W.simulate(so_far, [], {1: (8, 1), 2: (-8, 1)}, FIT, sims=10)[1] == 3).all()       # nothing left to play


def test_words_not_percentages():
    assert W.word(0.99) == "Almost certain" and W.word(0.5) == "Could go either way" and W.word(0.0) == "Out of reach"
    assert not any("%" in w for _, w in W.WORDS)


def test_learns_what_winners_share():
    rng, rows, winners = np.random.default_rng(1), [], {}
    for y in range(1990, 2020):
        x = rng.normal(size=(20, 2))
        winners[y] = int(x[:, 0].argmax())                  # voters only care about the first number
        rows += [{"y": y, "player_id": i, "a": v[0], "b": v[1], "part": 1.0, "mpg": 30.0} for i, v in enumerate(x)]
    q = A.candidates(pd.DataFrame(rows), ["a", "b"])
    w = A.learn(q, winners, ["a", "b"])
    assert w[0] > 1 and abs(w[1]) < w[0] / 4, w
    last = A._rank(q[q["y"] == 2019], w, ["a", "b"])
    assert last["player_id"].iloc[0] == winners[2019]


def test_supporting_cast():
    p = pd.DataFrame([{"y": 2020, "team": t, "player_id": i, "name": n, "impact": v, "min": 1000, "mpg": 30.0, "tg": 30}
                      for i, (t, n, v) in enumerate([("A", "Star", 9.0), ("A", "Mate", 5.0), ("A", "Bench", 0.0), ("B", "Solo", 9.0), ("B", "Weak", -1.0)])])
    c = A.add_cast(p).set_index("name")
    assert c.loc["Star", "help"] == 5.0 and c.loc["Star", "mate"] == "Mate" and c.loc["Mate", "mate"] == "Star"
    assert c.loc["Star", "cast"] == 2.5 and c.loc["Solo", "help"] == -1.0


def test_clutch_time():
    from engine import clutch
    play = lambda who, left, home, away, made=True, kind="Jump Shot", period=4, value=2: {
        "period": {"number": period}, "clock": {"displayValue": left}, "type": {"text": kind}, "shootingPlay": True, "scoringPlay": made,
        "scoreValue": value, "participants": [{"athlete": {"id": who}}], "homeScore": home, "awayScore": away}
    close, lines = clutch.parse({"plays": [
        play("a", "6:00", 90, 88),                                     # too early
        play("a", "4:59", 92, 88), play("b", "3:00", 92, 91, value=3), play("a", "2:00", 92, 91, made=False),
        play("a", "1:00", 93, 91, kind="Free Throw - 1 of 1", value=1),
        play("b", "0:50", 100, 91), play("b", "0:01", 100, 93)]})      # nine ahead by then: no longer close
    assert close and lines == {"a": [3, 1, 2, 1, 1], "b": [5, 2, 2, 0, 0]}, lines


def test_full_strength_and_series():
    from engine import power as W
    day = lambda i: pd.Timestamp("2020-11-01") + pd.Timedelta(days=i)
    g, t = [], []
    for i in range(20):                    # wins by 10 with all three stars, loses by 10 without
        star = i < 10
        t.append({"y": 2020, "game_id": f"g{i}", "team": "AAA", "wl": "W" if star else "L", "margin": 10.0 if star else -10.0, "date": day(i)})
        for pid in (1, 2, 3, 4, 5, 6) if star or i >= 18 else (2, 3, 4, 5, 6):
            if i >= 18 and pid == 1:
                pid = 1
            g.append({"y": 2020, "game_id": f"g{i}", "player_id": pid, "player_name": f"P{pid}", "team": "AAA", "date": day(i), "min": 30, "fg3a": 5,
                      "fg3m": 2, "fga": 10, "fgm": 5})
    empty = pd.DataFrame(columns=["y", "player_id", "min"])
    r = W.teams({"games": pd.DataFrame(g), "teams": pd.DataFrame(t), "playoffs": empty}, {(2020, 1): 9.0, (2020, 2): 5.0, (2020, 3): 4.0}, [2020]).iloc[0]
    assert r["net"] == 0 and r["whole"] > 2 and set(r["together"]) == {"P1", "P2", "P3"} and r["whole_n"] == 12, r
    # weights: the better team wins every series, so margin counts and noise doesn't
    rng = np.random.default_rng(3)
    teams = pd.DataFrame([{"y": y, "team": k, "capped": rng.normal(0, 5), "whole": rng.normal(), "honors": rng.normal(), "wp": 0.5}
                          for y in range(2000, 2030) for k in "ABCDEFGH"])
    net = teams.set_index(["y", "team"])["capped"]
    s = pd.DataFrame([{"y": y, "team": a, "opp": b, "won": net[y, a] > net[y, b]} for y in range(2000, 2030) for a, b in ("AB", "CD", "EF", "GH")])
    w = W.learn(teams, s)
    assert w["capped"] * 5 > 3 * abs(w["whole"]) and w["capped"] > 0, w
    assert W.tests(teams, s, [])[1] > 0.9
    # a postseason is called from earlier ones only: changing the last one can't touch the rest
    flipped = s.assign(won=np.where(s["y"] == 2029, ~s["won"], s["won"]))
    assert W.tests(teams, flipped, [])[1] < W.tests(teams, s, [])[1]
    assert W.tests(teams[teams["y"] < 2029], s[s["y"] < 2029], [])[2] == W.tests(teams, s, [])[2] - 4


def _league(years=range(2000, 2016), seed=5):
    """Made-up seasons: eight teams whose true strength decides games, series and every stat a little."""
    from engine import playoff_model as M
    rng, rows, s = np.random.default_rng(seed), [], []
    for y in years:
        true = dict(zip("ABCDEFGH", rng.normal(0, 5, 8)))
        for k, v in true.items():
            rows.append({"y": y, "team": k, **{c: v + rng.normal(0, 3) for c in {*M.SPREAD, *M.RESULTS}}, "wp": 0.5 + v / 40})
        s += [{"y": y, "team": a, "opp": b, "won": bool(true[a] + rng.normal(0, 2) > true[b])} for a, b in ("AB", "CD", "EF", "GH", "AC", "EG")]
    return pd.DataFrame(rows), pd.DataFrame(s)


def test_the_playoff_model():
    from engine import playoff_model as M
    t, s = _league()
    m = M.fit(t, s)
    assert np.corrcoef(M.score(t, m), t["wp"])[0, 1] > 0.8 and m["gap"] > 0
    called = M.blind(t, s, 2006)
    assert set(called["y"]) == set(range(2006, 2016)) and ((called["lean"] > 0) == called["won"]).mean() > 0.75
    # a postseason is called only from the ones before it: changing the last can't touch the rest
    flipped = M.blind(t, s.assign(won=np.where(s["y"] == 2015, ~s["won"], s["won"])), 2006)
    assert np.allclose(called["lean"], flipped["lean"])
    # surprises shrink the gaps, and never past the limits
    calm = pd.DataFrame({"y": np.repeat(range(2010, 2015), 12), "lean": 1.5, "won": True})
    wild = calm.assign(won=np.tile([True, False], 30))
    assert M.trust(wild, 2015) < 0.6 < M.trust(calm, 2015) and M.trust(calm.head(5), 2015) == 1.0
    assert M.tiers([2.0, 1.9, 1.7, 1.0, 0.9, -3.0]) == [1, 1, 1, 2, 2, 3]
    # a player lost for the season comes off every measure of results
    w = M.without(pd.DataFrame([{"wp": 0.6, "capped": 5.0, "net": 6.0, "adj": 5.0, "loss": 2.0, "honors": 3}])).iloc[0]
    assert (w["capped"], w["net"], w["adj"], w["honors"]) == (3.0, 4.0, 3.0, 3) and w["wp"] < 0.6


def test_playoff_memory():
    """The playoff rating: playoff games move it more, it lasts over the summer, and a day's rating stops at that day."""
    from engine import playoff_model as M
    ids = {"AAA": 1, "BBB": 2}
    def season(y, margin):
        return [{"y": y, "game_id": f"{y}{i}{k}", "date": pd.Timestamp(year=y, month=11, day=1) + pd.Timedelta(days=10 * i), "team": k, "team_id": ids[k], "opp": o, "home": k == "AAA",
                 "wl": "W" if (margin > 0) == (k == "AAA") else "L", "margin": float(margin if k == "AAA" else -margin)} for i in range(8) for k, o in (("AAA", "BBB"), ("BBB", "AAA"))]
    po = pd.DataFrame([{"y": 2000, "game_id": f"p{i}", "date": pd.Timestamp("2001-05-01") + pd.Timedelta(days=i), "team": k, "opp": o, "home": k == "AAA", "pts": 90 + 15 * (k == "BBB")}
                       for i in range(4) for k, o in (("AAA", "BBB"), ("BBB", "AAA"))])
    r = M.memory({"teams": pd.DataFrame(season(2000, 5) + season(2001, 5)), "playoffs": po}, 2000, ["11-15", None])
    assert 0 < r[2000, "AAA", "11-15"] < r[2000, "AAA", None], r
    assert abs(r[2000, "AAA", None] + r[2000, "BBB", None]) < 1e-9
    # beaten in the playoffs: the next season starts behind, though it won every regular-season game
    assert r[2001, "AAA", "11-15"] < r[2000, "AAA", "11-15"] and r[2001, "BBB", "11-15"] > r[2000, "BBB", "11-15"]


def test_why_a_team_is_where_it_is():
    from engine import power_words as W
    p = lambda **k: pd.Series({**dict.fromkeys(W.GROUPS, 0.0), **k})
    x = {"record_rank": 16, "rank": 6, "margin_rank": 11, "defense_rank": 12, "shooting_rank": 12, "rec": "16-16", "net": 2.0, "title": True, "finals": False, "rounds": 7, "star": "A B", "lost": None}
    assert W.sentence(p(past=0.4, honors=0.26, tested=0.13), x) == "Ahead of their 16-16 record, thanks to last season's title and a rotation with recent award winners."
    behind = W.sentence(p(record=0.2, margin=-0.2), {**x, "record_rank": 4, "rank": 9, "rec": "18-9", "net": -1.2, "lost": "C D"})
    assert behind == "Behind their 18-9 record because of losing C D for the season and being outscored by 1.2 a game."
    # what it says about the playoffs is checked against the playoffs
    low = {**x, "record_rank": 20, "rank": 20, "rec": "11-18", "title": False}
    assert "slide since their last playoff run" in W.sentence(p(past=-0.3), {**low, "rounds": 3}) and "no playoff series won" in W.sentence(p(past=-0.3), {**low, "rounds": 0})
    assert "an 11-18 record" in W.sentence(p(record=-0.3), low) and "a 12-18 record" in W.sentence(p(record=-0.3), {**low, "rec": "12-18"})
    assert W.sentence(p(), low).startswith("Close to average")


def test_what_each_tier_means():
    from engine import power_words as W
    spread = lambda *sizes: [k for k, n in enumerate(sizes, 1) for _ in range(n)]
    now = W.tier_lines(spread(3, 14, 6, 5, 2))
    assert now[0] == "The title favorites" and "conference semifinals" in now[1] and "play-in" in now[2] and "next season" in now[4]
    assert W.tier_lines(spread(1, 7, 8, 14))[:3] == ["The team to beat", "Built for a run to the conference finals", "Playoff teams looking to steal a round"]
    for sizes in ((30,), (12, 18), (5, 5, 5, 5, 5, 5), (3, 4, 4, 4, 5, 5, 5), (2, 20, 8)):
        lines = W.tier_lines(spread(*sizes))
        assert len(lines) == len(sizes) and all(lines), (sizes, lines)


def test_rankings_are_logged_weekly():
    import sqlite3
    from engine import playoff_model as M
    c = sqlite3.connect(":memory:")
    M.log(c, "2026-12-28", {"current": {"SAS": 2.0, "BOS": 1.0}, "record": {"SAS": 0.8, "BOS": 0.9}})
    M.log(c, "2027-01-04", {"current": {"SAS": 0.0, "BOS": 1.0}})
    assert c.execute("SELECT model, team FROM power_log WHERE place = 1 ORDER BY day, model").fetchall() == [("current", "SAS"), ("record", "BOS"), ("current", "BOS")]


def test_a_ranking_every_monday():
    import json
    import sqlite3
    from engine import playoff_model as M, power as W
    c, y = sqlite3.connect(":memory:"), int(CURRENT_SEASON[:4])
    start = pd.Timestamp(year=y, month=10, day=20)
    days = [(start + pd.Timedelta(days=2 * i)).strftime("%Y-%m-%d") for i in range(20)]
    pd.DataFrame([{"season": CURRENT_SEASON, "game_date": d, "team": t, "wl": "W"} for d in days for t in ("SAS", "BOS")]).to_sql("team_games", c, index=False)
    pd.DataFrame([{"game_id": "0021", "date_est": days[-1], "status": 3}]).to_sql("schedule", c, index=False)
    last = pd.Timestamp(days[-1])
    monday = last + pd.Timedelta(days=7 - last.weekday())
    due = W.mondays(c, monday)
    assert due[-1] == monday.strftime("%Y-%m-%d") and all(pd.Timestamp(d).weekday() == 0 for d in due) and due == sorted(due)
    assert W.mondays(c, monday - pd.Timedelta(days=1)) == due[:-1], "not before Monday"
    assert W.mondays(c, monday + pd.Timedelta(days=30)) == due, "no games, no new ranking"
    # ten games each before the first one
    assert sum(d < due[0] for d in days) >= 10
    # Sunday's game isn't in yet: wait, but not forever
    c.execute("INSERT INTO schedule VALUES ('0022', ?, 1)", ((monday - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),))
    assert W.mondays(c, monday) == due[:-1] and W.mondays(c, monday + pd.Timedelta(days=W.WAIT)) == due
    c.execute("DELETE FROM schedule WHERE game_id = '0022'")
    # kept weeks are read, not worked out again; one too early to rank is left out
    for t in ("games", "playoff_games", "advanced", "player_awards"):
        c.execute(f"CREATE TABLE {t} (x)")
    c.execute(W.WEEKS)
    week = lambda order, **more: json.dumps({"as_of": "", "tiers": ["The two to beat"], "teams": [{"rank": i, "team": t, "strength": 60.0 - i, "tier": 1, "record": "1-1", "reason": f"Why {t}."} for i, t in enumerate(order, 1)], **more})
    for d in due[:-2]:
        c.execute("INSERT INTO power_weeks VALUES (?, ?, ?)", (d, M.VERSION, week([])))
    c.execute("INSERT INTO power_weeks VALUES (?, ?, ?)", (due[-2], M.VERSION, week(["BOS", "SAS"])))
    c.execute("INSERT INTO power_weeks VALUES (?, ?, ?)", (due[-1], M.VERSION, week(["SAS", "BOS"], method=[])))
    old, W._weeks = W._weeks, lambda *a: 1 / 0
    try:
        o = W.build(c, monday + pd.Timedelta(days=1))
    finally:
        W._weeks = old
    assert o["monday"] == due[-1] and [w["monday"] for w in o["weeks"]] == [due[-1], due[-2]] and o["weeks"][1]["teams"][0] == ["BOS", 59.0, 1, "1-1", "Why BOS."]
    assert [(t["team"], t["was"]) for t in o["teams"]] == [("SAS", 2), ("BOS", 1)]


def test_blowouts_are_capped():
    from engine import power as W
    day = lambda i: pd.Timestamp("2020-11-01") + pd.Timedelta(days=i)
    t = [{"y": 2020, "game_id": f"g{i}", "team": k, "wl": "W" if m > 0 else "L", "margin": m, "date": day(i)}
         for i in range(12) for k, m in (("AAA", 40.0 if i < 6 else 2.0), ("BBB", -40.0 if i < 6 else -2.0))]
    g = [{"y": 2020, "game_id": f"g{i}", "player_id": p + (10 if k == "BBB" else 0), "player_name": f"{k}{p}", "team": k, "date": day(i), "min": 30,
          "fg3a": 4, "fg3m": 1, "fga": 10, "fgm": 6 if k == "AAA" else 4} for i in range(12) for k in ("AAA", "BBB") for p in range(6)]
    empty = pd.DataFrame(columns=["y", "player_id", "min"])
    r = W.teams({"games": pd.DataFrame(g), "teams": pd.DataFrame(t), "playoffs": empty}, {}, [2020]).set_index("team")
    assert r.loc["AAA", "net"] == 21 and r.loc["AAA", "capped"] == 8.5, r
    # opponents' twos are the other team's, and lower is better
    assert abs(r.loc["AAA", "p2"] - 5 / 6) < 1e-9 and abs(r.loc["AAA", "o2p"] + 0.5) < 1e-9, r


def test_honors_come_from_earlier_seasons():
    from engine import power as W
    won = {("mvp", 1): {2018}, ("mvp", 2): {2019}, ("finals_mvp", 1): {2010}, ("all_nba", 1): {2018, 2019}, ("all_nba", 2): {2020}, ("all_defensive", 3): {2017}}
    # two recent MVPs count once, an old Finals MVP not at all, and 2020's All-NBA isn't out yet
    assert W.honors(won, [1, 2, 3], 2020) == 3, W.honors(won, [1, 2, 3], 2020)
    assert W.honors(won, [2], 2021) == 2 and W.honors({}, [1], 2020) == 0


def test_the_page_doesnt_give_the_recipe():
    """Teams are compared in broad categories; what moves the number isn't listed."""
    from engine import power as W
    names = [n for n, _ in W.CATEGORIES]
    assert len(names) <= 6 and any(len(c) > 1 for _, c in W.CATEGORIES)
    page = (ROOT / "web" / "index.html").read_text()
    body = page[page.index("function renderPower("):].split("\nfunction ")[0]
    assert "counts" not in body and "m.value" not in body
    source = (ROOT / "engine" / "power.py").read_text()
    text = source[source.index("def method("):source.index("def at_this_point(")]
    for word in ("BLOWOUT", "HONORS", "All-NBA", "All-Defensive", "capped", "COST", "Four things", "four things"):
        assert word not in text, word


def test_out_for_the_season():
    import sqlite3
    from engine import injuries as J
    from engine import power as W
    report = {"injuries": [{"injuries": [
        {"status": "Out", "athlete": {"displayName": "Luka Doncic"}, "details": {"returnDate": "2027-10-01", "type": "Knee"}},
        {"status": "Out", "athlete": {"displayName": "Back Soon"}, "details": {"returnDate": "2027-03-01"}},
        {"status": "Day-To-Day", "athlete": {"displayName": "Fine"}, "details": {"returnDate": "2027-10-01"}},
        {"status": "Out", "athlete": {"displayName": "No Date"}}]}]}
    conn = sqlite3.connect(":memory:")
    assert J.out_for_playoffs(conn, 2026, "2026-12-25") == set()          # no report yet
    pd.DataFrame(J.parse(report)).assign(updated="2026-12-24").to_sql("injury_report", conn, index=False)
    assert J.out_for_playoffs(conn, 2026, "2026-12-25") == {"luka doncic"}
    assert J.out_for_playoffs(conn, 2026, "2027-01-20") == set(), "an old report is ignored"
    c = sqlite3.connect(":memory:")
    assert J.standing(c, "A B", "2026-12-25") is None                      # no report
    pd.DataFrame([("A B", "Out", "2026-12-30", "Knee"), ("C D", "Out", "2027-10-01", "Achilles"), ("E F", "Day-To-Day", "2026-12-26", "Illness"),
                  ("G H", "Out", "2026-12-20", "Rest")], columns=["player", "status", "returns", "part"]).assign(updated="2026-12-24").to_sql("injury_report", c, index=False)
    assert [J.standing(c, n, "2026-12-25") for n in ("A B", "C D", "E F", "G H", "I J")] == [
        "is out with a knee injury, expected back around Dec 30", "is out for the season with an achilles injury", "is day-to-day with an illness", "is out", ""]
    assert J.standing(c, "A B", "2027-01-20") is None                      # too old to say
    # losing the star lowers the score, and more the better he is; an unhurt team doesn't move
    day = lambda i: pd.Timestamp("2020-11-01") + pd.Timedelta(days=i)
    t = [{"y": 2020, "game_id": f"g{i}", "team": k, "wl": w, "margin": m, "date": day(i)} for i in range(12) for k, w, m in (("AAA", "W", 8.0), ("BBB", "L", -8.0))]
    g = [{"y": 2020, "game_id": f"g{i}", "player_id": p + b, "player_name": f"P{p + b}", "team": k, "date": day(i), "min": 32, "fg3a": 4, "fg3m": 1, "fga": 10, "fgm": 5}
         for i in range(12) for k, b in (("AAA", 0), ("BBB", 10)) for p in range(1, 7)]
    data = {"games": pd.DataFrame(g), "teams": pd.DataFrame(t), "playoffs": pd.DataFrame(columns=["y", "player_id", "min"]), "awards": {("mvp", 1): {2019}}}
    impact, w = {(2020, 1): 7.0, (2020, 2): 1.0}, {"capped": 0.1, "wp": 3.0, "whole": 0.1, "honors": 0.2}
    score = lambda out: W.rate(W.teams(data, impact, [2020], None, out).set_index("team"), w)
    whole, star, other = score(frozenset()), score({1}), score({2})
    assert star["AAA"] < other["AAA"] < whole["AAA"] and star["BBB"] == whole["BBB"], (whole, star, other)
    r = W.teams(data, impact, [2020], None, {1}).set_index("team").loc["AAA"]
    assert abs(r["loss"] - W.COST * 9 * 32 / 48) < 1e-9 and r["honors"] == 0 and r["gone"] == ["P1"] and r["capped"] == 8, r


def test_injury_history():
    from engine import power as W
    share = {(2020, 1): 0.5, (2021, 1): 0.1, (2015, 1): 0.9}
    assert abs(W.past(share, 2022, 1) - 0.3) < 1e-9 and W.past(share, 2022, 2) is None
    assert W.band(0.0) == "under 5%" and W.band(0.25) == "25 to 40%" and W.band(1.0) == "over 40%"


def test_award_points():
    """100 is the average past winner; points keep the ranking's order and its gaps."""
    past = pd.DataFrame([{"y": 2000, "player_id": 1, "score": 3.0}, {"y": 2000, "player_id": 2, "score": 9.0},
                         {"y": 2001, "player_id": 3, "score": 5.0}, {"y": 2002, "player_id": 4, "score": 1.0}])
    assert A.scale(past, {2000: 1, 2001: 3}) == 4.0          # 2002's winner isn't known; 2000's No. 2 didn't win
    assert A.scale(past, {}) is None and A.scale(past.assign(score=-1.0), {2000: 1}) is None


def test_the_breakdown_waits_for_a_tap():
    page = (ROOT / "web" / "index.html").read_text()
    body = page[page.index("function renderAwards("):].split("\nfunction ")[0].split("\n// ")[0]
    assert 'el("details", {},' in body and "open:" not in body
    row = body[body.index('el("summary"'):body.index('class: "aw-more"')]
    assert "aw-pts" in row and "p.why" not in row and "p.story" not in row and "p.note" not in row


def test_nothing_on_the_page_is_odds():
    """The award page and the win table never carry a chance."""
    source = (ROOT / "engine" / "award_race.py").read_text() + (ROOT / "engine" / "season_wins.py").read_text()
    assert not re.search(r":\.\d%\}", source), "a percentage is formatted for display"
    page = (ROOT / "web" / "index.html").read_text()
    for name in ("renderAwards",):
        body = page[page.index(f"function {name}("):].split("\nfunction ")[0].split("\nasync function ")[0]
        assert "%" not in body, name


if __name__ == "__main__":
    import traceback
    failed = 0
    for name, test in list(globals().items()):
        if not name.startswith("test_"):
            continue
        try:
            test()
            print(f"PASS {name}")
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    sys.exit(1 if failed else 0)
