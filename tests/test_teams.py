"""Team answers (engine/team_facts.py), and never answering a different question.
Run: venv/bin/python tests/test_teams.py"""

import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from engine import team_facts as F  # noqa: E402
from engine.parser import parse, unread_words  # noqa: E402
from engine.vocab import CURRENT_SEASON  # noqa: E402

Y = F.YEAR

READS = [
    ("Hawks home record", "team_split", {"team": "ATL", "filters": {"home_away": "home"}}),
    ("Hawks record against winning teams", "team_split", {"filters": {"quality": "winning"}}),
    ("Celtics record in overtime all time", "team_split", {"filters": {"overtime": True}, "ever": True}),
    ("Best road record this season", "team_split", {"filters": {"home_away": "away"}, "season": CURRENT_SEASON}),
    ("best record in january all time", "team_split", {"filters": {"month": 1}, "ever": True}),
    ("Hawks three point percentage", "team_stat", {"team": "ATL", "stat": "fg3_pct"}),
    ("Hawks pace by season", "team_stat", {"stat": "pace", "by_season": True}),
    ("Which team shoots the best from three?", "team_rank", {"stat": "fg3_pct"}),
    ("Which team allows the fewest points?", "team_rank", {"stat": "opp_pts", "most": "least"}),
    ("Best offense ever", "team_rank", {"stat": "ortg", "ever": True}),
    ("Longest winning streak ever", "team_streak", {"result": "W"}),
    ("Hawks longest losing streak", "team_streak", {"team": "ATL", "result": "L"}),
    ("Most points by a team in a game ever", "team_game", {"stat": "pts", "least": False}),
    ("Biggest blowout this season", "team_game", {"stat": "margin"}),
    ("How rare is a 150-point team game?", "team_rare", {"stat": "pts", "n": 150}),
    ("How often do teams make 25 threes?", "team_rare", {"stat": "fg3m", "n": 25}),
    ("How many titles do the Celtics have?", "team_history", {"kind": "titles", "team": "BOS"}),
    ("NBA championships by team", "team_history", {"kind": "titles_all"}),
    ("When did the Knicks last make the Finals?", "team_history", {"kind": "last_finals"}),
    ("Hawks playoff record", "team_history", {"kind": "playoffs"}),
    ("what are the fewest losses in the playoffs in the 21st century?", "playoff_runs", {"kind": "fewest", "from": 2001}),
    ("Best playoff record ever", "playoff_runs", {"kind": "best"}),
    ("fewest playoff losses since 2010", "playoff_runs", {"kind": "fewest", "from": 2010}),
    ("Lakers playoff record since 2000", "team_history", {"kind": "playoffs", "from": 2000}),
    ("Warriors 2017 playoff record", "playoff_runs", {"kind": "one", "team": "GSW", "season": "2016-17"}),
    ("Hawks all-time leading scorer", "franchise_leaders", {"team": "ATL", "stat": "pts"}),
    ("Hawks roster", "roster", {"team": "ATL"}),
    ("Did the Hawks win?", "last_game", {"team": "ATL"}),
    ("Youngest team in the NBA", "ages", {"who": "team", "oldest": False}),
    ("most blocks in a game ever", "player_record", {"stat": "blk"}),
    ("most points in a playoff game", "player_record", {"stat": "pts", "playoffs": True}),
    ("players with 30 points and 0 turnovers this season", "game_search", {"conditions": {"pts": 30}, "none": ["tov"]}),
    ("lebron james playoff stats", "playoff_averages", {"player": "LeBron James"}),
    ("jordan finals stats", "playoff_averages", {"player": "Michael Jordan", "finals": True}),
    # these stay what they were
    ("Lakers vs Celtics", "team_matchup", {}), ("What do the Lakers struggle with?", "team_profile", {}), ("Lakers defensive rating", "defense", {}),
    ("Who leads the Hawks in rebounds?", "league_leaders", {"team": "ATL"}), ("LeBron's best playoff run", "playoff_campaigns", {}), ("Hawks next game", "team_schedule", {}),
]


def test_reads_team_questions():
    for q, category, want in READS:
        got, params = parse(q)
        assert got == category, (q, got, params)
        for k, v in want.items():
            assert params.get(k) == v, (q, k, params)
        assert not unread_words(q, got), (q, unread_words(q, got))


def test_never_answers_a_different_question():
    """A part we can't read is said, not skipped."""
    from engine.parser import ask
    for q, said in (("LeBron points in the 4th quarter this season", "quarter"), ("Curry threes in the first half", "half"), ("Jokic assists off the bench", "bench"),
                    ("Wembanyama blocks on sundays", "sundays"), ("rookie scoring leaders", "rookies"), ("Durant points in overtime", "overtime")):
        r = ask(q)
        assert r["category"] == "partial" and said in r["answer"], (q, r["category"], r["answer"])
    r = ask("LeBron points in the 4th quarter this season")
    assert r["data"]["nearby"] == "LeBron points this season"
    # what's left has to be a sentence, or it isn't offered
    assert ask("Which team has LeBron scored the most total points against?")["data"]["nearby"] is None


def _db():
    """Two teams: AAA (id 1) and BBB (id 2), five games this season. AAA wins at
    home, once in overtime, loses on the road, the last on a back-to-back."""
    conn = sqlite3.connect(":memory:")
    days = ["2026-11-01", "2026-11-05", "2026-12-01", "2026-12-10", "2026-12-11"]
    games = [(days[0], True, 110, 100, 240), (days[1], True, 103, 100, 265), (days[2], True, 120, 90, 240), (days[3], False, 95, 99, 240), (days[4], False, 90, 111, 240)]
    t, g = [], []
    for i, (day, home, a, b, mins) in enumerate(games):
        for me, foe, own, other, at in (("ATL", "BOS", a, b, home), ("BOS", "ATL", b, a, not home)):
            m = f"{me} {'vs.' if at else '@'} {foe}"
            t.append({"season": CURRENT_SEASON, "game_id": f"g{i}", "game_date": day, "team_id": 1 if me == "ATL" else 2, "team": me, "matchup": m, "wl": "W" if own > other else "L", "pts": own, "plus_minus": own - other})
            for p in range(5):
                g.append({"game_id": f"g{i}", "player_id": (10 if me == "ATL" else 20) + p, "player_name": f"{me}{p}", "season_id": f"2{Y}", "game_date": pd.Timestamp(day).strftime("%b %d, %Y"), "matchup": m,
                          "wl": "W" if own > other else "L", "min": mins / 5, "fgm": 8, "fga": 16, "fg3m": 3 if me == "ATL" else 2, "fg3a": 8, "ftm": 2, "fta": 4, "oreb": 2, "dreb": 6, "reb": 8, "ast": 5, "stl": 1,
                          "blk": 1 + (p == 0 and i == 2) * 6, "tov": 2 * (p > 0), "pf": 3, "pts": 30 if p == 0 else 10})
    pd.DataFrame(t).to_sql("team_games", conn, index=False)
    pd.DataFrame(g).to_sql("games", conn, index=False)
    pd.DataFrame([{"team": x, "season": CURRENT_SEASON, "name": n} for x, n in (("ATL", "Atlanta Hawks"), ("BOS", "Boston Celtics"))]).to_sql("team_names", conn, index=False)
    return conn


def test_playoff_runs():
    runs = {(2000, "LAL"): (4, 15, 1), (2016, "GSW"): (4, 16, 1), (2007, "BOS"): (4, 16, 10), (1982, "PHL"): (3, 12, 1)}
    finals = {2000: ("LAL", "PHI"), 2016: ("GSW", "CLE"), 2007: ("BOS", "LAL"), 1982: ("PHL", "LAL")}
    old = F.box, F._then, F._playoffs
    F.box, F._then, F._playoffs = (lambda c: None), (lambda c: lambda code, season: f"City {code}"), (lambda c: (runs, finals))
    try:
        say = lambda **p: F.playoff_runs(None, p)["answer"]
        assert say(kind="fewest", **{"from": 2001}) == "The 2017 GSW and the 2001 LAL each lost just once on the way to the title, the fewest by a champion in the 21st century."
        assert say(kind="most") == "The 2008 BOS lost 10 times on the way to the title, the most by a champion ever."
        assert say(kind="best", to=1999) == "The 1983 PHL went 12-1 on the way to the title, the best playoff record by a champion through 1999."
    finally:
        F.box, F._then, F._playoffs = old
    for q in ("fewest home losses in the playoffs", "fewest losses in the 2017 playoffs", "fewest losses in the playoffs since the trade"):
        assert parse(q)[0] != "playoff_runs", q


def test_situations():
    conn = _db()
    say = lambda **f: F.team_split(conn, {"team": "ATL", "filters": f, "season": CURRENT_SEASON})["answer"]
    assert "3-0 at home" in say(home_away="home") and "0-2 on the road" in say(home_away="away")
    assert "1-0 in overtime" in say(overtime=True) and "1-1 in games decided by 5 or less" in say(close=True)
    assert "0-1 on the second night of back-to-backs" in say(back_to_back=True) and "1-2 in December" in say(month=12)
    assert "haven't played" in say(month=1)
    # both teams see the same games from their own side
    assert "2-0 at home" in F.team_split(conn, {"team": "BOS", "filters": {"home_away": "home"}, "season": CURRENT_SEASON})["answer"]


def test_stats_and_ranks():
    conn = _db()
    r = F.team_stat(conn, {"team": "ATL", "stat": "fg3_pct"})
    assert "37.5% from three" in r["answer"] and "1st in the league" in r["answer"], r["answer"]
    r = F.team_stat(conn, {"team": "ATL", "stat": "opp_pts"})           # allowed 100, 100, 90, 99, 111
    assert "allow 100.0 points" in r["answer"] and "1st" in r["answer"], r["answer"]
    assert "Hawks" in F.team_rank(conn, {"stat": "fg3_pct"})["answer"] and "Celtics" in F.team_rank(conn, {"stat": "fg3_pct", "worst": True})["answer"]
    # "worst defense" is the most allowed, "fewest points allowed" the least
    assert "Celtics" in F.team_rank(conn, {"stat": "opp_pts", "worst": True})["answer"] and "Hawks" in F.team_rank(conn, {"stat": "opp_pts", "most": "least"})["answer"]


def test_streaks_nights_and_records():
    conn = _db()
    r = F.team_streak(conn, {"team": "ATL", "result": "W"})
    assert "3 games" in r["answer"] and F.team_streak(conn, {"team": "ATL", "result": "L"})["table"].iloc[0]["games"] == 2
    assert "by 30, 120-90" in F.team_game(conn, {"team": "ATL", "stat": "margin"})["answer"]
    assert "120" in F.team_game(conn, {"stat": "pts"})["answer"] and "90" in F.team_game(conn, {"stat": "pts", "least": True})["answer"]
    r = F.team_rare(conn, {"stat": "pts", "n": 110})                    # 110, 120 and 111
    assert "3 times" in r["answer"] and "never" in F.team_rare(conn, {"stat": "pts", "n": 200})["answer"], r["answer"]
    b = F.player_record(conn, {"stat": "blk", "season": CURRENT_SEASON})
    assert "7" in b["answer"] and b["table"].iloc[0]["blk"] == 7
    s = F.game_search(conn, {"conditions": {"pts": 30}, "none": ["tov"], "season": CURRENT_SEASON})
    assert "10 games" in s["answer"], s["answer"]
    assert "ATL0" in F.franchise_leaders(conn, {"team": "ATL", "stat": "pts"})["answer"]


if __name__ == "__main__":
    import traceback
    failed = 0
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            try:
                test()
                print(f"PASS {name}")
            except Exception:
                failed += 1
                print(f"FAIL {name}")
                traceback.print_exc()
    sys.exit(1 if failed else 0)
