"""Big-game tests: parsing, and the handler on a small synthetic history.

    venv/bin/python tests/test_history.py

Offline: no nba_api calls; the history comes from a hand-built table.
"""

import json
import os
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

os.environ["COURTSIDE_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from engine import handlers, history  # noqa: E402
from engine.parser import parse, unread_words  # noqa: E402
from engine.vocab import CURRENT_SEASON  # noqa: E402

PARSE_CASES = [
    ("How rare is a 46-point, 15-rebound game?", "big_game", {"line": {"pts": 46, "reb": 15}}),
    ("How often has anyone had 35 points, 11 assists and 7 rebounds?", "big_game",
     {"line": {"pts": 35, "ast": 11, "reb": 7}}),
    ("Who has the most 40 point games this season?", "big_game",
     {"line": {"pts": 40}, "most": True, "season": CURRENT_SEASON}),
    ("How remarkable is a 46 point 15 rebound game for Wembanyama?", "big_game",
     {"line": {"pts": 46, "reb": 15}, "player": "Victor Wembanyama"}),
    # a player's own count stays a game_count question
    ("How many 30-point games does Luka have against the Lakers?", "game_count",
     {"player": "Luka Dončić", "conditions": {"pts": 30}, "opponent": "LAL"}),
]


def _season(label, team_pts, team_reb, games):
    return {"season": label, "player_games": 1000, "team_games": 100,
            "team_pts": team_pts, "team_reb": team_reb, "team_ast": 25, "team_stl": 8,
            "team_blk": 5, "team_fg3m": 10, "team_fga": 85, "team_fta": 22, "team_oreb": 10,
            "team_tov": 14, "coverage_pts": 1, "coverage_reb": 1, "coverage_ast": 1,
            "coverage_stl": 1, "coverage_blk": 1, "coverage_fg3m": 1}, games


def _game(season, date, name, pts, reb):
    return {"season": season, "game_id": f"{season}{date}{name}", "game_date": date,
            "player_id": 1, "player_name": name, "team": "AAA", "matchup": "AAA vs. BBB",
            "wl": "W", "min": 40, "pts": pts, "reb": reb, "ast": 2, "stl": 1, "blk": 1,
            "fg3m": 0, "fgm": 15, "fga": 30, "ftm": 5, "fta": 6, "tov": 2}


def _db():
    tmp = Path(tempfile.mkdtemp())
    shutil.copy(ROOT / "evals" / "snapshot.db", tmp / "t.db")
    conn = sqlite3.connect(tmp / "t.db")
    rows = [
        _season("1962-63", 120, 70, [_game("1962-63", "1963-01-01", "Old Big", 50, 25),
                                     _game("1962-63", "1963-02-01", "Old Big", 47, 21)]),
        _season("1999-00", 100, 44, [_game("1999-00", "2000-01-01", "Nineties", 46, 16)]),
        _season(CURRENT_SEASON, 112, 44, [_game(CURRENT_SEASON, "2026-11-04", "Now Star", 52, 24),
                                          _game(CURRENT_SEASON, "2026-12-13", "Now Star", 46, 15)]),
    ]
    conn.execute(history.CREATE_GAMES)
    conn.execute(history.CREATE_SEASONS)
    for summary, games in rows:
        history.store_season(conn, pd.DataFrame(games), summary)
    return tmp / "t.db"


def test_parse_cases():
    for question, category, params in PARSE_CASES:
        assert parse(question) == (category, params), (question, parse(question))
        assert unread_words(question, category) == [], question


def test_scale_and_decades():
    seasons = pd.DataFrame([_season("1962-63", 120, 70, [])[0],
                            _season(CURRENT_SEASON, 112, 44, [])[0]])
    # 46 x 120/112 = 49.3 -> 49; 15 x 70/44 = 23.9 -> 24
    assert history.scale({"pts": 46, "reb": 15}, seasons, CURRENT_SEASON, ["1962-63"]) == \
        {"pts": 49, "reb": 24}


def test_big_game_answer():
    old = handlers.DB_PATH, handlers._FAILED_PATH
    handlers.DB_PATH = _db()
    handlers._FAILED_PATH = handlers.DB_PATH.parent / "failed.jsonl"
    try:
        r = handlers.follow_query("big_game", {"line": {"pts": 46, "reb": 15}})
        a = r["answer"]
        assert a.startswith("46+ points and 15+ rebounds has happened 2 times this season, "
                            "all by Now Star."), a
        more = r["analysis"]
        assert "It happened 3 times before this season, back to 1962-63" in more, more
        assert "The last was Nineties on Jan 1, 2000." in more, more
        sixties = r["table"].set_index("decade").loc["1960s"]
        assert sixties["equivalent"] == "49 points and 24 rebounds", sixties
        assert sixties["games_meeting_equivalent"] == 1, sixties        # 50/25 yes, 47/21 no
        chart = r["data"]["chart"]
        assert chart["type"] == "rarity" and chart["current"] == CURRENT_SEASON, chart
        rows = {x["season"]: x for x in chart["seasons"]}
        assert sum(x["games"] for x in chart["seasons"]) == 5, chart["seasons"]
        now = rows[CURRENT_SEASON]
        assert now["games"] == 2 and now["leader"] == "Now Star", now
        # rates are per full season at today's league size (30 teams x 82 games)
        assert now["rate"] == round(2 * 30 * 82 / now["team_games"], 1), now
        assert any(e["decade"] == "1960s" for e in chart["eras"]), chart["eras"]
        json.dumps(chart)
        r = handlers.follow_query("big_game", {"line": {"pts": 46}, "most": True})
        assert r["answer"].startswith("Now Star has the most games with 46+ points"), r["answer"]
        r = handlers.follow_query("big_game", {"line": {"pts": 46}, "most": True,
                                               "season": CURRENT_SEASON})
        assert r["answer"].endswith("this season: 2."), r["answer"]
    finally:
        handlers.DB_PATH, handlers._FAILED_PATH = old


if __name__ == "__main__":
    failed = 0
    for test in (test_parse_cases, test_scale_and_decades, test_big_game_answer):
        try:
            test()
            print(f"PASS {test.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {test.__name__}\n{e}")
    sys.exit(1 if failed else 0)
