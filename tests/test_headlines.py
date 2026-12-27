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
from engine.parser import normalize  # noqa: E402
from engine.headlines import (FRAME_SCHEMA, empty_frame, frame_for,  # noqa: E402
                              frame_with_model, frame_with_rules, questions)

RULES_CASES = [
    ("Cooper Flagg has 35 points, 11 assists and 7 rebounds as the Mavericks beat the Bucks",
     "big_game", "Cooper Flagg", {"pts": 35, "ast": 11, "reb": 7}),
    ("Julius Randle's turnaround jumper at the buzzer gives Knicks win over Pistons",
     "game_winner", "Julius Randle", {}),
    ("Rockets coach Ime Udoka ejected after yelling at officials", "off_court", "", {}),
    # about the game: "injury news" doesn't mean anyone in it is out
    ("Spurs vs. Knicks live updates, injury news, where to watch", "preview", "", {}),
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


def test_nobody_is_out_unless_the_headline_says_so():
    body = "Victor Wembanyama and the Spurs visit the Knicks on Christmas."
    for title in ("Spurs vs. Knicks live updates, injury news, where to watch", "Spurs at Knicks: how to watch, injury report, start time", "Star guard to miss several weeks with ankle sprain"):
        f = frame_with_rules(title, body)
        assert f["kind"] != "injury_out" and f["main_player"] == "", (title, f["kind"], f["main_player"])
    f = frame_with_rules("Giannis Antetokounmpo to miss two weeks with calf strain", body)
    assert f["kind"] == "injury_out" and f["main_player"] == "Giannis Antetokounmpo"


def test_a_shared_surname_goes_by_the_team():
    """"Thompson, Pistons" is Ausar, however many points Klay has."""
    from engine import parser as P
    shared = {"thompson": [(17000, "Klay Thompson", True), (3000, "Amen Thompson", True), (1800, "Ausar Thompson", True), (9000, "Mychal Thompson", False)],
              "murray": [(9000, "Jamal Murray", True), (8000, "Dejounte Murray", True)]}
    teams = {"Klay Thompson": ("DAL", {"GSW", "DAL"}), "Amen Thompson": ("HOU", {"HOU"}), "Ausar Thompson": ("DET", {"DET"}),
             "Mychal Thompson": (None, {"POR", "LAL"}), "Jamal Murray": ("DEN", {"DEN"}), "Dejounte Murray": ("PHX", {"SAS", "ATL", "PHX"})}
    kept = {n: getattr(P, n) for n in ("_shared_surnames", "_surname_teams", "_ambiguous_names", "_name_tables")}
    full, last = P._name_tables()
    try:
        P._shared_surnames, P._surname_teams = (lambda: shared), (lambda: teams)
        P._ambiguous_names = lambda: {"murray": ["Jamal Murray", "Dejounte Murray"]}
        P._name_tables = lambda: ({**full, **{normalize(n): n for n in teams}}, {**{k: v for k, v in last.items() if k != "murray"}, "thompson": "Klay Thompson"})
        for title, who in (("Thompson, Pistons to visit Bulls", ["Ausar Thompson"]), ("Pistons' Thompson out", ["Ausar Thompson"]),
                           ("Thompson scores 22 as Rockets beat Suns", ["Amen Thompson"]), ("Thompson, Mavericks top Suns", ["Klay Thompson"]),
                           ("Klay Thompson hurt against Pistons", ["Klay Thompson"]), ("Klay hurt against Pistons", ["Klay Thompson"]),
                           ("Thompson scores 22 as Suns beat Bulls", []), ("Thompson scores 22", ["Klay Thompson"]),
                           ("Murray's 40 lifts Nuggets past Bulls", ["Jamal Murray"]), ("Murray scores 40", []),
                           ("Nuggets' Murray, Suns' Murray meet", ["Jamal Murray", "Dejounte Murray"])):
            got = headlines._players(title)
            assert got == who, (title, got)
        # in a question the team beside him says who he is, not the opponent
        names, found, _ = P._find_players("pistons thompson points")
        assert names == ["Ausar Thompson"] and not [f for f in found if f["kind"] == "team"], (names, found)
        names, found, _ = P._find_players("thompson vs pistons")
        assert names == ["Klay Thompson"] and [f["value"] for f in found if f["kind"] == "team"] == ["DET"], (names, found)
    finally:
        for n, f in kept.items():
            setattr(P, n, f)


def test_rules_frames():
    for title, kind, player, line in RULES_CASES:
        f = frame_with_rules(title)
        assert f["kind"] == kind, (title, f["kind"])
        assert f["main_player"] == player, (title, f["main_player"])
        for stat, value in line.items():
            assert f["stat_line"][stat] == value, (title, stat, f["stat_line"])
    f = frame_with_rules("Victor Wembanyama posts forty-one points and fifteen rebounds vs. Suns")
    assert f["stat_line"]["pts"] == 41 and f["stat_line"]["reb"] == 15, f["stat_line"]
    # the lede fills in what the headline leaves out; "19 of his 39" is 39
    f = frame_with_rules("Victor Wembanyama scores 15 of Spurs' last 16 points to close out Cavs",
                         "Victor Wembanyama scored 19 of his 39 points in the fourth quarter.")
    assert f["kind"] == "big_game" and f["stat_line"]["pts"] == 39, (f["kind"], f["stat_line"])
    assert ("How rare is a 39-point game?", "big_game") in questions(f), questions(f)
    # another player's "return" doesn't make it an injury story; the career high becomes a question
    f = frame_with_rules("Baylor Scheierman scores 25, Celtics roll past Wizards, spoil AJ Dybantsa's return",
                         "— Baylor Scheierman scored 25 points and had a career-high 14 rebounds, and the "
                         "Celtics won their sixth straight game.")
    assert f["kind"] == "season_high" and f["main_player"] == "Baylor Scheierman", f
    assert f["career_high"] == ["reb"], f["career_high"]
    assert ("Baylor Scheierman career high in rebounds", "best_games") in questions(f), questions(f)
    # a routine night for a star asks about this season, not a career count
    f = frame_with_rules("Nikola Jokic scores 30 points before getting ejected from Nuggets' win")
    assert ("How many 30-point games does Nikola Jokić have this season?", "game_count") in questions(f)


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
    # rules frames are rebuilt (cheap, and name matching improves) ...
    conn.execute("UPDATE headline_frames SET frame = ?", (json.dumps(empty_frame("other")),))
    assert frame_for(post, conn, use_model=False)["kind"] == "big_game"
    # ... and upgraded once a model is available; model frames are then kept
    model_frame = dict(headlines.FRAME_EXAMPLES[0][1])
    client = FakeClient(model_frame)
    no_title = lambda f: {k: v for k, v in f.items() if k != "title"}   # frames carry their headline
    assert no_title(frame_for(post, conn, use_model=True, client=client)) == no_title(model_frame)
    assert no_title(frame_for(post, conn, use_model=True, client=FakeClient())) == no_title(model_frame)
    assert conn.execute("SELECT source FROM headline_frames").fetchone()[0] == "model"


def test_roundups_and_legends():
    # a power-rankings summary that mentions a player in passing isn't about him
    f = headlines.frame_with_rules("NBA Power Rankings: 76ers crashing back to net-rating reality; "
                           "Heat take over top spot",
                           "Meanwhile, here comes another injury, plus Stephen Curry's return "
                           "continues floating the Warriors")
    assert f["kind"] == "feature" and f["players"] == [], f
    # "injury woes" in the summary doesn't make it an injury story; a retired
    # player beside a current one asks for the two at the same age
    f = headlines.frame_with_rules("Victor Wembanyama is nearing Wilt territory",
                           "Wembanyama reflected on how the Spurs are thriving through "
                           "their injury woes.")
    assert f["kind"] != "injury_out", f
    # telling a legend from a peer needs career years (player_bio, from seed.py):
    # without the seeded database (CI), that part is skipped
    if headlines._career_years("Victor Wembanyama") is None:
        print("  skipped the legend check: courtside.db has no player_bio (run seed.py)")
        return
    assert ("Victor Wembanyama vs Wilt Chamberlain at the same age",
            "compare_at_age") in headlines.questions(f), headlines.questions(f)


def test_what_the_story_is_about():
    kinds = {
        "Lakers' Luka Doncic out with quad injury for Christmas Day clash with Sixers": "injury_out",
        "Luka Doncic exits Lakers game due to quad contusion, does not return": "injury_out",
        "Thunder outlast the Zion Williamson-less Pelicans 108-98": "injury_out",
        "Stephen Curry plays through elbow injury as Warriors lose to Clippers": "injury_return",
        "Joel Embiid returns Friday from knee injury": "injury_return",
        "Could Kevin Durant sue Nike? How lifetime contracts work": "off_court",
    }
    for title, kind in kinds.items():
        assert frame_with_rules(title)["kind"] == kind, (title, frame_with_rules(title)["kind"])
    # a road trip isn't a comeback
    road = frame_with_rules("Victor Wembanyama, Spurs return to New York a revolutionized team")
    assert road["kind"] not in ("injury_return", "injury_out"), road
    # players named in passing in an expansion story get no question; expansion does
    vegas = frame_with_rules("Winners and losers of the NBA's expansion to Las Vegas: Seattle, LeBron James, more")
    assert questions(vegas) == [("How do expansion teams do in their first season?", "expansion")], questions(vegas)


def test_injury_asks_about_the_team():
    old = headlines.absence
    f = frame_with_rules("Lakers' Luka Doncic out with quad injury")
    try:
        headlines.absence = lambda p: ("LAL", 5, 0)
        assert questions(f)[0] == ("Lakers without Luka Dončić", "without"), questions(f)
        headlines.absence = lambda p: ("LAL", 0, 0)       # hasn't missed one yet
        assert "without" not in [c for _, c in questions(f)] and questions(f)
        # "aiming to return" while still out: his team without him, not his last 5 games
        back = frame_with_rules("Anthony Edwards aiming to return by late January")
        headlines.absence = lambda p: ("MIN", 27, 27)
        assert questions(back)[0] == ("Timberwolves without Anthony Edwards", "without"), questions(back)
        headlines.absence = lambda p: ("MIN", 5, 0)
        assert questions(back)[0][1] == "recent_games", questions(back)
    finally:
        headlines.absence = old


if __name__ == "__main__":
    failed = 0
    for test in (test_rules_frames, test_questions_pass_the_gate, test_frame_with_model,
                 test_frame_cache, test_roundups_and_legends,
                 test_what_the_story_is_about, test_injury_asks_about_the_team):
        try:
            test()
            print(f"PASS {test.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {test.__name__}\n{e}")
    sys.exit(1 if failed else 0)
