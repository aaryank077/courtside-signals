"""Team and star pages, what to ask next, and the tabs they hang from.
Run: venv/bin/python tests/test_pages.py"""

import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from engine import next_questions as N, primes  # noqa: E402

PAGE = (ROOT / "web" / "index.html").read_text()


def _context(**more):
    person = {"id": 1, "team": "LAL", "ppg": 34.0, "rpg": 7.0, "gp": 25, "missed": 5, "out": True, "hot": 0.0, "weight": 40.0, "jump": 1.0}
    c = {"people": {"Luka Dončić": person, "LeBron James": {**person, "id": 2, "ppg": 18.0, "missed": 0, "out": False, "weight": 30.0}},
         "form": {"LAL": 9, "BOS": 5}, "ranks": pd.DataFrame({k: [900.0, 1.0] for k in N.ALL_TIME}, index=[1, 2]), "names": {1: "Luka Dončić", 2: "LeBron James"},
         "ages": {}, "mvp": ["Victor Wembanyama", "Luka Dončić"], "dpoy": [], "power": {"LAL": 5, "BOS": 3}, "wins": {"LAL": {"55": "Could go either way", "60": "Unlikely", "65": "Out of reach"}}}
    return {**c, **more}


def test_only_asks_what_is_true_now():
    c = _context()
    qs = [q for _, q, _ in N.for_player("Luka Dončić", c)]
    assert "Lakers without Luka Dončić" in qs and "Where does Luka Dončić rank for MVP?" in qs
    assert "Luka Dončić last 5 games" not in qs, "he isn't hot"
    qs = [q for _, q, _ in N.for_player("LeBron James", c)]
    assert not any("without" in q or "MVP" in q for q in qs) and any("all-time" in q for q in qs)
    marks = [q for _, q, cat in N.for_team("LAL", c) if cat == "season_wins"]
    assert marks == ["Will the Lakers win 55 games?"], "the mark that's in doubt, not one out of reach"
    assert "Lakers last 10 games" in [q for _, q, _ in N.for_team("LAL", c)] and "Celtics last 10 games" not in [q for _, q, _ in N.for_team("BOS", c)]


def test_follow_ups_are_varied_and_answerable():
    from engine.parser import normalize, parse
    c = _context()
    body = {"question": "Lakers without Luka Dončić", "category": "without", "params": {"player": "Luka Dončić", "team": "LAL"}, "players": [{"name": "Luka Dončić", "id": 1}]}
    got = N.suggest(body, c)
    assert len(got) == N.SHOWN and len(set(got)) == len(got)
    kinds = [parse(q)[0] for q in got]
    assert len(set(kinds)) == len(kinds) and "unknown" not in kinds and "without" not in kinds, list(zip(got, kinds))
    assert normalize(body["question"]) not in map(normalize, got)
    assert N.suggest(body, None) == []
    # the stat asked about, for everyone
    assert "Who leads the league in blocks?" in N.suggest({"question": "Luka blocks vs the Kings", "category": "player_averages",
                                                           "params": {"player": "Luka Dončić", "stats": ["blk"], "opponent": "SAC"}, "players": []}, c)
    # one Finals leads to the one before
    assert "What decided the 2025 Finals?" in N.suggest({"question": "What decided the 2026 Finals?", "category": "series_recap", "params": {"season": "2025-26"}, "players": []}, c)


def test_long_names_in_shot_questions():
    from engine.parser import parse
    for name in ("Karl-Anthony Towns", "Shai Gilgeous-Alexander", "Stephen Curry"):
        got, params = parse(f"Where does {name} shoot best?")
        assert got == "shot_value" and params["player"] == name, (name, got, params)


def test_primes_come_as_columns():
    conn = sqlite3.connect(":memory:")
    row = {c: 1 for c in primes.SENT}
    pd.DataFrame([{**row, "bref_id": b, "player": n, "nba_id": i, "season": s, "z_pts": z, "pts": 25.04}
                  for b, n, i, s, z in (("a01", "A", 7.0, "2000-01", -1.0), ("a01", "A", None, "2001-02", 1.234), ("b01", "B", None, "1999-00", None))]).to_sql("prime_seasons", conn, index=False)
    p = primes.payload(conn)
    assert p["players"] == [["a01", "A", 7, 2], ["b01", "B", None, 1]]
    assert p["columns"]["season"] == ["2000-01", "2001-02", "1999-00"] and p["columns"]["z_pts"] == [0, 1.23, None] and p["columns"]["pts"][0] == 25
    json.dumps(p)


def test_a_page_is_published_and_opens_before_the_database():
    import server
    from engine import dbsync
    was = dbsync.ready.is_set()
    dbsync.ready.clear()
    try:
        server._LEADERS_CACHE[("page", "team", "SAS")] = (server.FOREVER, {"team": "SAS"})

        class Reply(server.Handler):
            def __init__(self, path):
                self.path, self.headers, self.got = path, {}, None

            def _json(self, status, body, headers=None, keep=None):
                self.got = status, body
        for path, want in (("/api/team?id=sas", 200), ("/api/team?id=BOS", 503), ("/api/player?id=1", 503)):
            r = Reply(path)
            r._route()
            assert r.got[0] == want, (path, r.got)
    finally:
        server._LEADERS_CACHE.clear()
        if was:
            dbsync.ready.set()


def test_a_name_alone_is_a_page():
    from engine.pages import named
    for q in ("atlanta hawks", "Hawks", "the Hawks?", "Atlanta", "ATLANTA HAWKS"):
        assert named(q) == {"kind": "team", "id": "ATL"}, (q, named(q))
    for q in ("nikola jokic", "Nikola Jokić", "jokic"):
        assert named(q) == {"kind": "player", "id": 203999}, (q, named(q))
    for q in ("Hawks last 10 games", "Jokic points", "Hawks vs Heat", "Jokic Nuggets", "hawks jokic", "Power rankings", "MVP race", "", "asdf", "What do the Hawks struggle with?"):
        assert named(q) is None, (q, named(q))


def test_readable_addresses():
    import server
    from engine import pages
    known = {"teams": [], "stars": [[203999, "Nikola Jokić", "DEN"], [1641705, "Victor Wembanyama", "SAS"]]}
    assert pages.address("player", "203999", known) == "nikola-jokic" and pages.address("team", "POR") == "trail-blazers" and pages.address("team", "PHI") == "76ers"
    assert pages.find("player", "victor-wembanyama", known) == "1641705" == pages.find("player", "1641705", known)
    assert pages.find("team", "celtics") == "BOS" == pages.find("team", "bos") and pages.find("player", "nobody-here", known) == ""
    assert len(pages._teams()) == 30
    for path in ("/player/victor-wembanyama", "/team/celtics", "/season", "/season/power", "/explore/shots", "/story/expansion", "/box/0022600459"):
        assert server.PLACES.match(path), path
    for path in ("/api/player", "/img/x.png", "/player/a/b", "/seasons", "/../server.py"):
        assert not server.PLACES.match(path), path


def test_the_tabs():
    nav = PAGE[PAGE.index('<nav class="tabs"'):]
    assert [t for t in ("ask", "season", "explore", "leaders") if f'data-tab="{t}"' in nav[:nav.index("</nav>")]] == ["ask", "season", "explore"]
    season = PAGE[PAGE.index('id="season" hidden'):PAGE.index('id="story"')]
    explore = PAGE[PAGE.index('id="xp" hidden'):PAGE.index('id="season" hidden')]
    for panel in ("standings", "power", "awards"):
        assert f'data-panel="{panel}"' in season and f'data-panel="{panel}"' not in explore, panel
    # careers belong to Explore, not to this season
    assert 'data-panel="alltime"' in explore and 'data-v="career"' not in season and "alltime" not in season
    # links shared before the change still open the right place
    assert 'name === "leaders"' in PAGE and 'panel === "power" || panel === "awards"' in PAGE


def test_address_is_a_question_or_a_place_never_both():
    # a bare "#explore" keeps the old ?q= in front of it: every address goes through address()
    import re
    calls = [line for line in PAGE.splitlines() if re.search(r"(push|replace)State\(", line)]
    assert calls
    for line in calls:
        assert "address(" in line or '"", url)' in line, line.strip()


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
