"""Box scores: ESPN's, the stored ones, and the home page's finished games.
Run: venv/bin/python tests/test_box.py"""

import json
import os
import sqlite3
import sys
from pathlib import Path

os.environ["COURTSIDE_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from engine import box  # noqa: E402
from engine.vocab import CURRENT_SEASON  # noqa: E402

SID = f"2{CURRENT_SEASON[:4]}"
KEYS = ["minutes", "points", "fieldGoalsMade-fieldGoalsAttempted", "threePointFieldGoalsMade-threePointFieldGoalsAttempted", "freeThrowsMade-freeThrowsAttempted", "rebounds", "assists", "turnovers",
        "steals", "blocks", "offensiveRebounds", "defensiveRebounds", "fouls", "plusMinus"]


def _summary(state="post"):
    man = lambda n, s, starter=True: {"athlete": {"displayName": n, "id": "1"}, "starter": starter, "didNotPlay": not s, "reason": "COACH'S DECISION" if not s else "", "stats": s}
    line = lambda pts, pm: ["30", str(pts), "8-16", "2-5", "2-2", "10", "4", "1", "1", "2", "3", "7", "2", pm]
    return {"header": {"competitions": [{"status": {"type": {"state": state, "shortDetail": "Final/OT"}}, "competitors": [
                {"homeAway": "home", "team": {"abbreviation": "NY"}, "score": "30", "linescores": [{"displayValue": "10"}, {"displayValue": "5"}, {"displayValue": "5"}, {"displayValue": "5"}, {"displayValue": "5"}]},
                {"homeAway": "away", "team": {"abbreviation": "SA"}, "score": "32", "linescores": [{"displayValue": "8"}, {"displayValue": "8"}, {"displayValue": "4"}, {"displayValue": "5"}, {"displayValue": "7"}]}]}]},
            "boxscore": {"teams": [{"team": {"abbreviation": "NY"}, "statistics": [{"name": "pointsInPaint", "displayValue": "14"}, {"name": "leadChanges", "displayValue": "6"}]}],
                         "players": [{"team": {"abbreviation": "NY"}, "statistics": [{"keys": KEYS, "athletes": [man("Jalen Brunson", line(20, "-2")), man("Josh Hart", line(10, "+1"), False), man("Resting Guy", [], False)]}]},
                                     {"team": {"abbreviation": "SA"}, "statistics": [{"keys": KEYS, "athletes": [man("Victor Wembanyama", line(32, "+2"))]}]}]}}


def _db():
    conn = sqlite3.connect(":memory:")
    row = lambda i, n, m, pts: {"game_id": "g1", "player_id": i, "player_name": n, "season_id": SID, "game_date": "Dec 25, 2026", "matchup": m, "wl": "W", **{k: 1 for k in box.LINE}, "pts": pts, "min": 30 - i, "tov": None}
    pd.DataFrame([row(1, "Jalen Brunson", "NYK vs. SAS", 20), row(2, "Josh Hart", "NYK vs. SAS", 10), row(3, "Victor Wembanyama", "SAS @ NYK", 32)]).to_sql("games", conn, index=False)
    pd.DataFrame([{"game_id": "g1", "date_est": "2026-12-25", "start_utc": "2026-12-25T17:00:00Z", "home": "NYK", "away": "SAS", "status": 3, "home_score": 30, "away_score": 32, "arena": "MSG"},
                  {"game_id": "g2", "date_est": "2026-12-26", "start_utc": "2026-12-26T23:00:00Z", "home": "BOS", "away": "MIA", "status": 1, "home_score": None, "away_score": None, "arena": "TD"},
                  {"game_id": "g0", "date_est": "2026-12-20", "start_utc": "2026-12-20T23:00:00Z", "home": "BOS", "away": "MIA", "status": 3, "home_score": 90, "away_score": 80, "arena": "TD"}]).to_sql("schedule", conn, index=False)
    pd.DataFrame([{"team": "NYK", "season": CURRENT_SEASON, "name": "New York Knicks"}, {"team": "SAS", "season": CURRENT_SEASON, "name": "San Antonio Spurs"}]).to_sql("team_names", conn, index=False)
    return conn


def test_reads_espn():
    g = box.parse(_summary())
    home, away = g["home"], g["away"]
    assert (home["abbr"], away["abbr"], home["score"], away["score"], g["detail"]) == ("NYK", "SAS", 30, 32, "Final/OT")
    assert sum(home["quarters"]) == 30 and sum(away["quarters"]) == 32 and len(home["quarters"]) == 5
    assert [p["starter"] for p in home["players"]] == [True, False] and home["sat"][0]["name"] == "Resting Guy"
    assert home["totals"]["pts"] == home["score"] and home["totals"]["fg3m"] == 4 and home["players"][0]["plus_minus"] == -2
    assert home["extras"] == {"paint": 14, "lead_changes": 6}


def test_a_stored_game_keeps_its_extras():
    conn = _db()
    box.forget()
    g = box.game(conn, "g1")
    assert g["away"]["name"] == "San Antonio Spurs" and g["home"]["score"] == 30 and g["home"]["quarters"] == [] and g["arena"] == "MSG"
    assert g["home"]["totals"]["tov"] is None, "a stat nobody has isn't shown as 0"
    box.save(conn, "g1", 7, _summary())
    box.forget()
    g = box.game(conn, "g1")
    assert g["home"]["quarters"] == [10, 5, 5, 5, 5] and g["home"]["extras"]["paint"] == 14 and g["home"]["players"][0]["starter"] and not g["home"]["players"][1]["starter"]
    json.dumps(g)


def test_not_started_and_not_there():
    conn = _db()
    box.forget()
    g = box.game(conn, "g2")
    assert g["state"] == "pre" and g["home"]["players"] == [] and g["start"]
    assert box.game(conn, "nope") is None


def test_finished_games_stay_two_days():
    conn = _db()
    got = box.recent(conn, today="2026-12-26")
    assert [g["game_id"] for g in got] == ["g1"] and got[0]["away"]["top"] == ("Victor Wembanyama", 32), got
    assert box.recent(conn, today="2026-12-27") == []
    # one that's over on ESPN's scoreboard before the database has it
    live = [{"key": "MIA@BOS", "state": "post", "start": "2026-12-26T23:00Z", "away_score": 85, "home_score": 131}]
    got = box.recent(conn, live, today="2026-12-26")
    assert [(g["game_id"], g["home"]["score"]) for g in got] == [("g2", 131), ("g1", 30)], got


def test_espn_is_asked_once():
    conn, calls = _db(), []
    box.forget()
    old, real = box._espn, __import__("engine.fetch", fromlist=["x"]).no_network
    import engine.fetch as fetch
    now = pd.Timestamp("2026-12-26T03:00:00").timestamp()
    try:
        fetch.no_network = lambda: False
        box._espn = lambda when: calls.append(1) or box.parse(_summary())
        for _ in range(3):
            assert box.game(conn, "g1", now=now)["home"]["quarters"]
        assert len(calls) == 1, "a finished game is kept"
        box.forget()
        calls.clear()
        box._espn = lambda when: calls.append(1) or box.parse(_summary("in"))
        for later in (0, 5, 10, box.LIVE_TTL + 1):
            box.game(conn, "g1", now=now + later)
        assert len(calls) == 2, "a live one is asked for again only once it's old"
    finally:
        box._espn, fetch.no_network = old, real
        box.forget()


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
