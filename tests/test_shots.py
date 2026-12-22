"""Shot-value tests: parsing, and the handler on a small synthetic shot table.

    venv/bin/python tests/test_shots.py

Offline: no nba_api calls; the shots come from a hand-built table.
"""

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

from engine import handlers  # noqa: E402
from engine.parser import parse, unread_words  # noqa: E402
from engine.vocab import CURRENT_SEASON  # noqa: E402

CURRY = 201939
PARSE_CASES = [
    ("How many points per shot does Randle score on turnaround jumpers?", "shot_value",
     {"player": "Julius Randle", "action": "Turnaround", "action_word": "turnaround"}),
    ("Where does Julius Randle shoot best?", "shot_value", {"player": "Julius Randle"}),
    ("Curry points per shot from the corner three", "shot_value",
     {"player": "Stephen Curry", "zone": "corner three"}),
    ("Where does Curry score best?", "shot_value", {"player": "Stephen Curry"}),
    ("Randle points per shot at the buzzer", "shot_value", {"player": "Julius Randle", "late": True}),
    ("Giannis dunks this season", "shot_value",
     {"player": "Giannis Antetokounmpo", "action": "Dunk", "action_word": "dunks",
      "season": CURRENT_SEASON}),
]


def _shot(zone_basic, zone_area, value, made, action="Jump Shot", period=1, mins=5, secs=0):
    return {"player_id": CURRY, "player_name": "Stephen Curry", "season": CURRENT_SEASON,
            "game_id": "1", "game_event_id": 1, "game_date": "20261201", "period": period,
            "minutes_remaining": mins, "seconds_remaining": secs, "action_type": action,
            "shot_type": f"{value}PT Field Goal", "zone_basic": zone_basic,
            "zone_area": zone_area, "zone_range": "x", "distance": 20, "loc_x": 0, "loc_y": 0,
            "made": made, "htm": "GSW", "vtm": "LAL"}


def _db():
    tmp = Path(tempfile.mkdtemp())
    shutil.copy(ROOT / "evals" / "snapshot.db", tmp / "t.db")
    conn = sqlite3.connect(tmp / "t.db")
    corner = [_shot("Left Corner 3", "Left Side(L)", 3, m) for m in (1, 1, 0, 0)]
    mid = [_shot("Mid-Range", "Center(C)", 2, m, action="Turnaround Jump Shot")
           for m in (1, 0, 0, 0)]
    late = [_shot("Mid-Range", "Center(C)", 2, 1, period=4, mins=0, secs=3)]
    pd.DataFrame(corner + mid + late).to_sql("shots", conn, index=False)
    pd.DataFrame([
        {"season": CURRENT_SEASON, "zone_basic": "Left Corner 3", "zone_area": "Left Side(L)",
         "zone_range": "x", "fga": 100, "fgm": 40, "fg_pct": 0.4},
        {"season": CURRENT_SEASON, "zone_basic": "Mid-Range", "zone_area": "Center(C)",
         "zone_range": "x", "fga": 100, "fgm": 50, "fg_pct": 0.5},
    ]).to_sql("zone_averages", conn, index=False)
    conn.commit()
    return tmp / "t.db"


def test_parse_cases():
    for question, category, params in PARSE_CASES:
        assert parse(question) == (category, params), (question, parse(question))
        assert unread_words(question, category) == [], question


def test_shot_value_against_league():
    old = handlers.DB_PATH, handlers._FAILED_PATH
    handlers.DB_PATH = _db()
    handlers._FAILED_PATH = handlers.DB_PATH.parent / "failed.jsonl"
    try:
        # corner 3s: 2 of 4 = 1.50 per shot; league 40% x 3 = 1.20
        r = handlers.follow_query("shot_value", {"player": "Stephen Curry", "zone": "corner three"})
        assert "1.50 points per corner three" in r["answer"], r["answer"]
        assert "would score 1.20 from the same spots, 0.30 less" in r["analysis"], r["analysis"]
        # turnarounds: 1 of 4 = 0.50; league 50% x 2 = 1.00
        r = handlers.follow_query("shot_value", {"player": "Stephen Curry",
                                                 "action": "Turnaround", "action_word": "turnaround"})
        assert "0.50 points per turnaround shot" in r["answer"] and "0.50 more" in r["analysis"]
        # final 24 seconds of the 4th: the one late make
        r = handlers.follow_query("shot_value", {"player": "Stephen Curry", "late": True})
        assert "2.00 points per end-of-game shot" in r["answer"] and "Small sample: 1" in r["analysis"]
        # all 9 shots: (6 + 2 + 2) / 9
        r = handlers.follow_query("shot_value", {"player": "Stephen Curry"})
        assert "1.11 points per shot" in r["answer"], r["answer"]
        chart = r["data"]["chart"]
        assert chart["type"] == "court" and chart["hexes"], chart
        assert sum(h["fga"] for h in chart["hexes"]) == r["data"]["fga"], chart
        assert all(isinstance(h["vs"], float) for h in chart["hexes"])
        r = handlers.follow_query("shot_value", {"player": "Stephen Curry", "season": "1990-91"})
        assert r["error"] and "start in 1996-97" in r["answer"]
    finally:
        handlers.DB_PATH, handlers._FAILED_PATH = old


if __name__ == "__main__":
    failed = 0
    for test in (test_parse_cases, test_shot_value_against_league):
        try:
            test()
            print(f"PASS {test.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {test.__name__}\n{e}")
    sys.exit(1 if failed else 0)
