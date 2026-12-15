"""Headline -> question tests: rules frames, the parse gate, the model path
with a fake client, and the frame cache.

    venv/bin/python tests/test_headlines.py

Offline: no nba_api or model calls.
"""

import json
import os
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ["COURTSIDE_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import headlines  # noqa: E402
from engine.headlines import (FRAME_SCHEMA, empty_frame, frame_for,  # noqa: E402
                              frame_with_model, frame_with_rules, questions)

RULES_CASES = [
    ("Cooper Flagg has 35 points, 11 assists and 7 rebounds as the Mavericks beat the Bucks",
     "big_game", "Cooper Flagg", {"pts": 35, "ast": 11, "reb": 7}),
    ("Julius Randle's turnaround jumper at the buzzer gives Knicks win over Pistons",
     "game_winner", "Julius Randle", {}),
    ("Rockets coach Ime Udoka ejected after yelling at officials", "off_court", "", {}),
    ("Celtics vs. Knicks Game Highlights", "highlights", "", {}),
    ("Giannis Antetokounmpo (calf) to miss at least two weeks", "injury_out",
     "Giannis Antetokounmpo", {}),
]


class FakeClient:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        usage = SimpleNamespace(input_tokens=1, output_tokens=1)
        if reply == "refusal":
            return SimpleNamespace(stop_reason="refusal", content=[], usage=usage)
        text = SimpleNamespace(type="text", text=json.dumps(reply))
        return SimpleNamespace(stop_reason="end_turn", content=[text], usage=usage)


def test_rules_frames():
    for title, kind, player, line in RULES_CASES:
        f = frame_with_rules(title)
        assert f["kind"] == kind, (title, f["kind"])
        assert f["main_player"] == player, (title, f["main_player"])
        for stat, value in line.items():
            assert f["stat_line"][stat] == value, (title, stat, f["stat_line"])
    f = frame_with_rules("Victor Wembanyama posts forty-one points and fifteen rebounds vs. Suns")
    assert f["stat_line"]["pts"] == 41 and f["stat_line"]["reb"] == 15, f["stat_line"]


def test_questions_pass_the_gate():
    big = empty_frame("big_game")
    big.update(main_player="Victor Wembanyama")
    big["stat_line"].update(pts=46, reb=15)
    qs = questions(big)
    cats = [c for _, c in qs]
    assert "big_game" in cats and "game_count" in cats, qs
    assert any(q.startswith("How rare is a 46-point, 15-rebound game") for q, _ in qs), qs

    small = empty_frame("big_game")
    small.update(main_player="Victor Wembanyama")
    small["stat_line"].update(pts=23)
    assert [c for _, c in questions(small)] == ["best_games"], questions(small)

    gw = empty_frame("game_winner")
    gw.update(main_player="Julius Randle", shot={"action": "turnaround jumper", "late": True})
    qs = questions(gw)
    assert qs and all(c == "shot_value" for _, c in qs), qs
    assert "turnaround jumpers" in qs[0][0], qs

    assert questions(empty_frame("off_court")) == []
    # a template whose output the parser can't read is dropped, not shown
    old = headlines.QUESTIONS_BY_KIND["debut"]
    headlines.QUESTIONS_BY_KIND["debut"] = lambda f: [("vibes check on the zebras", "career_stat")]
    try:
        assert questions(empty_frame("debut")) == []
    finally:
        headlines.QUESTIONS_BY_KIND["debut"] = old


def test_frame_with_model():
    reply = headlines.FRAME_EXAMPLES[1][1]
    client = FakeClient(reply)
    f = frame_with_model("Randle buzzer-beater", client=client, model="claude-opus-5-5")
    assert f == reply
    call = client.calls[0]
    assert call["output_config"]["format"]["schema"] is FRAME_SCHEMA
    assert call["messages"][-1]["content"] == "Randle buzzer-beater"
    assert len(call["messages"]) == 2 * len(headlines.FRAME_EXAMPLES) + 1
    assert frame_with_model("x", client=FakeClient("refusal"), model="claude-opus-5-5") is None
    assert frame_with_model("x", client=FakeClient(RuntimeError("down")),
                            model="claude-opus-5-5") is None
    assert frame_with_model("x", client=FakeClient({"kind": "nonsense"}),
                            model="claude-opus-5-5") is None


def test_frame_cache():
    conn = sqlite3.connect(":memory:")
    post = {"title": RULES_CASES[0][0], "url": "https://example.com/a"}
    f = frame_for(post, conn, use_model=False)
    assert f["kind"] == "big_game"
    # rules frames are reused when there's no model ...
    conn.execute("UPDATE headline_frames SET frame = ?", (json.dumps(empty_frame("other")),))
    assert frame_for(post, conn, use_model=False)["kind"] == "other"
    # ... and upgraded once a model is available; model frames are then kept
    model_frame = dict(headlines.FRAME_EXAMPLES[0][1])
    client = FakeClient(model_frame)
    assert frame_for(post, conn, use_model=True, client=client) == model_frame
    assert frame_for(post, conn, use_model=True, client=FakeClient()) == model_frame
    assert conn.execute("SELECT source FROM headline_frames").fetchone()[0] == "model"


if __name__ == "__main__":
    failed = 0
    for test in (test_rules_frames, test_questions_pass_the_gate, test_frame_with_model,
                 test_frame_cache):
        try:
            test()
            print(f"PASS {test.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {test.__name__}\n{e}")
    sys.exit(1 if failed else 0)
