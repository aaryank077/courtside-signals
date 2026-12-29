"""Going online: ESPN's box scores fill the same tables, a published
database is swapped in safely, and visitors' questions survive the swap.
Offline: synthetic games, and "downloads" from local files.

    venv/bin/python tests/test_deploy.py
"""

import json
import os
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

os.environ["COURTSIDE_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from engine import boxscores, dbsync, popular, ratelimit, refresh  # noqa: E402
from engine.vocab import CURRENT_SEASON  # noqa: E402

Y = int(CURRENT_SEASON[:4])


boxscores.FULL_GAME = 2     # these tests' games have one player a side


def _athlete(espn_id, name, pts, played=True):
    made = pts // 2
    values = {"minutes": "31", "points": pts, "rebounds": 10, "assists": 10, "turnovers": 1, "steals": 0,
              "blocks": 0, "offensiveRebounds": 0, "defensiveRebounds": 10, "fouls": 2, "plusMinus": "+4",
              "fieldGoalsMade-fieldGoalsAttempted": f"{made}-{pts}",
              "threePointFieldGoalsMade-threePointFieldGoalsAttempted": "0-0",
              "freeThrowsMade-freeThrowsAttempted": f"{pts - 2 * made}-2"}
    return list(values), {"athlete": {"id": str(espn_id), "displayName": name}, "didNotPlay": not played,
                          "stats": [str(v) for v in values.values()] if played else []}


def _box(home_pts, away_pts, home="LAL", away="BOS"):
    def side(code, *players):
        return {"team": {"abbreviation": code},
                "statistics": [{"keys": players[0][0], "athletes": [a for _, a in players]}]}
    return {"boxscore": {"players": [
        side(away, _athlete(22, "Jayson Tatum", away_pts)),
        side(home, _athlete(11, "Luka Doncic", home_pts), _athlete(99, "Did Not Play", 0, played=False))]}}


def _event(eid, day, home_pts=0, away_pts=0, state="post", completed=True, kind="STD", slug="regular-season",
           home="LAL", away="BOS"):
    # 7:30 p.m. Eastern is the next day in UTC, as ESPN writes it
    start = (pd.Timestamp(day) + pd.Timedelta(days=1)).strftime("%Y-%m-%dT00:30Z")
    team = lambda where, code, pts: {"homeAway": where, "score": str(pts), "team": {
        "abbreviation": code, "location": "", "name": ""}}
    return {"id": eid, "date": start, "season": {"slug": slug},
            "status": {"type": {"state": state, "completed": completed, "shortDetail": ""}},
            "competitions": [{"type": {"abbreviation": kind}, "venue": {"fullName": "Arena"},
                              "competitors": [team("home", home, home_pts), team("away", away, away_pts)]}]}


def _refresh(conn, events, boxes, today):
    """boxscores.refresh with the network replaced; returns (result, box scores read)."""
    read = []

    def fake(url):
        if "scoreboard" in url:
            month = url.split("dates=")[1][:6]
            return {"events": [e for e in events if e["date"][:7].replace("-", "") == month]}
        read.append(url.split("event=")[1])
        return boxes[read[-1]]

    def once(fetch, label, attempts=1):
        try:
            return fetch()
        except Exception:
            return None
    names = ("_get", "no_network", "with_retries")
    old = [getattr(boxscores, n) for n in names]
    boxscores._get, boxscores.no_network, boxscores.with_retries = fake, lambda: False, once
    try:
        return boxscores.refresh(conn, pause=0, today=today), read
    finally:
        for n, v in zip(names, old):
            setattr(boxscores, n, v)


def _schedule(conn, rows):
    pd.DataFrame([{"game_id": g, "start_utc": "", "date_est": d, "status": 1, "status_text": "", "arena": "",
                   "city": "", "label": "", "home_id": 0, "home": "LAL", "home_city": "", "home_name": "",
                   "home_score": 0, "away_id": 0, "away": "BOS", "away_city": "", "away_name": "",
                   "away_score": 0} for g, d in rows]).to_sql("schedule", conn, index=False)


def test_espn_fills_every_table():
    conn = sqlite3.connect(":memory:")
    pd.DataFrame([
        {"stat": "pts", "rank": 1, "player_id": 7, "player_name": "Legend", "value": 50.0, "active": 0},
        {"stat": "pts", "rank": 2, "player_id": 1629029, "player_name": "Luka Dončić", "value": 10.0, "active": 1},
    ]).to_sql("all_time_leaders", conn, index=False)
    _schedule(conn, [("0022600001", f"{Y}-11-01"), ("0022600002", f"{Y}-11-10"), ("0022600003", f"{Y}-11-12")])
    events = [_event("p", f"{Y}-10-05", 9, 9, slug="preseason"), _event("a", f"{Y}-11-01", 40, 30),
              _event("b", f"{Y}-11-10", 20, 26), _event("c", f"{Y}-11-12", state="pre", completed=False),
              _event("cup", f"{Y}-12-11", 90, 80, kind="CC")]
    boxes = {"a": _box(40, 30), "b": _box(20, 26)}
    n, read = _refresh(conn, events, boxes, f"{Y}-11-11")
    assert n == 2 and read == ["a", "b"], (n, read)

    q = lambda sql: conn.execute(sql).fetchall()
    # the NBA's ids and the database's spelling, and nobody who didn't play
    assert q("SELECT game_id, player_id, player_name, matchup, wl FROM games WHERE matchup LIKE 'LAL%' "
             "ORDER BY game_id") == [("0022600001", 1629029, "Luka Dončić", "LAL vs. BOS", "W"),
                                    ("0022600002", 1629029, "Luka Dončić", "LAL vs. BOS", "L")]
    assert q("SELECT COUNT(*) FROM games") == [(4,)]
    assert q("SELECT game_date, plus_minus FROM team_games WHERE team = 'LAL' ORDER BY game_id") == \
        [(f"{Y}-11-01", 10), (f"{Y}-11-10", -6)]
    assert q("SELECT gp, w, l, pts, td3 FROM league_stats WHERE player_id = 1629029") == [(2, 1, 1, 60, 2)]
    assert q("SELECT gp, pts, team FROM season_totals_all WHERE player_id = 1629029") == [(2.0, 60.0, "LAL")]
    assert q("SELECT gp, pts FROM career_totals WHERE player_name = 'Jayson Tatum'") == [(2, 56)]
    assert q("SELECT player_name, team FROM league_games WHERE pts = 40") == [("Luka Dončić", "LAL")]
    assert q("SELECT player_name, rank FROM all_time_leaders ORDER BY rank") == \
        [("Luka Dončić", 1), ("Jayson Tatum", 2)]
    assert q("SELECT game_id, status, home_score FROM schedule ORDER BY game_id") == \
        [("0022600001", 3, 40), ("0022600002", 3, 20), ("0022600003", 1, 0)]
    assert refresh.data_through(conn) == f"{Y}-11-10"
    # an NBA.com update the same day isn't skipped
    assert q("SELECT fetched FROM gamelogs_done") == [("",)]
    assert q("SELECT * FROM refresh_log WHERE key IN ('league', 'upcoming', 'schedule')") == []
    assert not refresh.behind(conn, f"{Y}-11-13") and refresh.behind(conn, f"{Y}-11-14")

    # the next day: only recent games are read again, and a correction replaces the old line
    events[2], boxes["b"] = _event("b", f"{Y}-11-10", 22, 26), _box(22, 26)
    n, read = _refresh(conn, events, boxes, f"{Y}-11-12")
    assert n == 0 and read == ["b"], (n, read)
    assert q("SELECT gp, pts FROM career_totals WHERE player_id = 1629029") == [(2, 62)]
    assert q("SELECT COUNT(*) FROM games") == [(4,)]


def test_unfinished_box_score_is_retried():
    conn = sqlite3.connect(":memory:")
    events = [_event("a", f"{Y}-11-01", 40, 30), _event("b", f"{Y}-11-02", 9, 8)]
    n, _ = _refresh(conn, events, {"a": _box(40, 30), "b": _box(9, 5)}, f"{Y}-11-20")   # points missing
    assert n == 1
    n, read = _refresh(conn, events, {"b": _box(9, 8)}, f"{Y}-11-20")
    assert n == 1 and read == ["b"], (n, read)


def test_partly_stored_game_is_completed():
    conn = sqlite3.connect(":memory:")
    events = [_event("a", f"{Y}-11-01", 40, 30)]
    _refresh(conn, events, {"a": _box(40, 30)}, f"{Y}-11-20")
    conn.execute("DELETE FROM games WHERE player_name = 'Jayson Tatum'")
    n, _ = _refresh(conn, events, {"a": _box(40, 30)}, f"{Y}-11-20")
    assert n == 1 and conn.execute("SELECT COUNT(*) FROM games").fetchone() == (2,)


def test_a_finished_game_is_added_at_once():
    """engine/fresh.py: a final goes in without the daily job, whole or not at all."""
    from engine import fresh
    path = Path(tempfile.mkdtemp()) / "c.db"
    conn = sqlite3.connect(path)
    _schedule(conn, [("0022600001", f"{Y}-11-01"), ("0022600002", f"{Y}-11-10"), ("0022600003", f"{Y}-11-11")])
    _refresh(conn, [_event("a", f"{Y}-11-01", 40, 30), _event("b", f"{Y}-11-10", state="pre", completed=False)], {"a": _box(40, 30)}, f"{Y}-11-05")
    live = [{"home": "LAL", "away": "BOS", "state": "post", "start": f"{Y}-11-11T00:30Z"}]
    lakers = frozenset(("LAL", "BOS"))
    old = boxscores._get, fresh._today
    fresh._today, box = (lambda: f"{Y}-11-10"), _box(20, 11)
    fresh._tried.clear()
    boxscores._get = lambda url: {"events": [_event("b", f"{Y}-11-10", 20, 26)]} if "scoreboard" in url else box
    try:
        assert fresh.pending(conn) == set(), "tonight's game isn't over by the schedule alone"
        assert fresh.pending(conn, live) == {(f"{Y}-11-10", lakers)}
        # the box score doesn't add up yet: nothing changes, and it's asked again soon
        assert fresh.add(path, fresh.pending(conn, live))["games"] == 0
        assert fresh.pending(conn, live) == set() and 5 <= fresh.retry_in(conn, live) <= fresh.SOON
        assert fresh.pending(conn, live, now=time.time() + fresh.SOON + 1)
        box = _box(20, 26)
        # a failure halfway leaves every table as it was
        update, boxscores.update_leaders = boxscores.update_leaders, lambda *a: 1 / 0
        try:
            fresh.add(path, {(f"{Y}-11-10", lakers)})
            raise AssertionError("it should have failed")
        except ZeroDivisionError:
            pass
        finally:
            boxscores.update_leaders = update
        assert conn.execute("SELECT COUNT(*) FROM games").fetchone() == (2,) and conn.execute("SELECT gp FROM league_stats").fetchall() == [(1,), (1,)]
        got = fresh.add(path, {(f"{Y}-11-10", lakers)})
        assert got["games"] == 1 and got["teams"] == {"LAL", "BOS"} and 1629029 in got["players"], got
        assert conn.execute("SELECT w, l, pts FROM league_stats WHERE player_id = 1629029").fetchone() == (1, 1, 60)
        assert conn.execute("SELECT status, home_score FROM schedule WHERE game_id = '0022600002'").fetchone() == (3, 20)
        assert conn.execute("SELECT COUNT(*) FROM game_extras").fetchone()[0] <= 2
        assert fresh.pending(conn, live) == set() and fresh.retry_in(conn, live) is None
        # asleep overnight: the next day it's missing by the schedule
        fresh._today = lambda: f"{Y}-11-12"
        assert fresh.missing(conn) == {(f"{Y}-11-11", lakers)}
    finally:
        boxscores._get, fresh._today = old
        fresh._tried.clear()


def test_moved_and_unknown_games():
    conn = sqlite3.connect(":memory:")
    _schedule(conn, [("0022600001", f"{Y}-11-01"), ("0022600002", f"{Y}-12-20")])
    # the first meeting was postponed to Nov 5; a third isn't in the stored schedule at all
    events = [_event("a", f"{Y}-11-05", 40, 30), _event("b", f"{Y}-12-20", state="pre", completed=False),
              _event("c", f"{Y}-12-09", state="pre", completed=False)]
    _refresh(conn, events, {"a": _box(40, 30)}, f"{Y}-11-20")
    assert conn.execute("SELECT game_id, date_est FROM schedule ORDER BY date_est").fetchall() == \
        [("0022600001", f"{Y}-11-05"), ("002Ec", f"{Y}-12-09"), ("0022600002", f"{Y}-12-20")]


def test_new_player_gets_a_temporary_id():
    rows = [{"player_name": "Nobody Knowsyet", "espn_id": 5}]
    got = boxscores.name_players(sqlite3.connect(":memory:"), rows, pd.DataFrame())
    assert got[0]["player_id"] == boxscores.TEMP_ID + 5


def _db(path, games, extra=()):
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE games (game_id TEXT)")
    conn.executemany("INSERT INTO games VALUES (?)", [(str(i),) for i in range(games)])
    for sql in extra:
        conn.execute(sql)
    conn.commit()
    conn.close()


def test_publish_and_swap():
    tmp = Path(tempfile.mkdtemp())
    _db(tmp / "master.db", 5, ["CREATE TABLE asked_questions (key TEXT)",
                              "INSERT INTO asked_questions VALUES ('private')"])
    packed = dbsync.pack(tmp / "master.db", tmp / "courtside.db.gz", {"findings": [{"id": "x"}]})

    live = tmp / "server" / "courtside.db"
    live.parent.mkdir()
    _db(live, 1, ["CREATE TABLE headline_frames (url TEXT PRIMARY KEY, frame TEXT)",
                  "INSERT INTO headline_frames VALUES ('u', 'f')"])
    reader = sqlite3.connect(live)          # a request in progress keeps its old copy
    assert reader.execute("SELECT COUNT(*) FROM games").fetchone() == (1,)
    told = []
    assert dbsync.sync(live, lambda: told.append(1), url=packed.as_uri())
    assert told == [1]
    assert reader.execute("SELECT COUNT(*) FROM games").fetchone() == (1,)
    reader.close()
    conn = sqlite3.connect(live)
    assert conn.execute("SELECT COUNT(*) FROM games").fetchone() == (5,)
    assert conn.execute("SELECT * FROM headline_frames").fetchall() == [("u", "f")]
    assert not conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'asked_questions'").fetchone()
    conn.close()
    assert dbsync.shipped(live)["findings"][0] == [{"id": "x"}]
    # the same version again: nothing is replaced
    assert not dbsync.sync(live, lambda: told.append(1), url=packed.as_uri()) and told == [1]


def test_home_page_before_the_database():
    import json
    import server
    from engine import handlers, prepared, scheduled
    tmp = Path(tempfile.mkdtemp())
    answer = {"question": "x", "category": "record", "source": "rules", "answer": "Yes.", "params": {}}
    dbsync.pack_home(tmp / dbsync.HOME_ASSET, {"findings": [{"id": "s"}], "standings": {"east": []},
                                              "status": {"data_through": "2026-12-23"}},
                     {prepared.key("Is it ready?"): prepared.pack(answer)})
    old = handlers.DB_PATH, dbsync.ready.is_set()
    handlers.DB_PATH = tmp / "courtside.db"
    dbsync.ready.clear()
    folder, scheduled.FOLDER = scheduled.FOLDER, tmp          # whatever is scheduled today isn't part of this
    try:
        assert server._while_loading("/api/findings")[0] == 503          # nothing in yet
        dbsync.load_home(handlers.DB_PATH, server._new_home, url=(tmp / dbsync.HOME_ASSET).as_uri())
        assert server._while_loading("/api/findings") == (200, [{"id": "s"}])
        assert server._while_loading("/api/standings") == (200, {"east": []})
        assert server._while_loading("/api/ask", "is it READY")[1]["answer"] == "Yes."
        assert server._while_loading("/api/ask", "something else")[0] == 503
        assert server._while_loading("/api/primes")[0] == 503
        assert server._status() == {"ready": False, "data_through": "2026-12-23", "behind": False}
        assert not handlers.DB_PATH.exists()          # an empty database would be taken for the real one
    finally:
        scheduled.FOLDER = folder
        handlers.DB_PATH = old[0]
        dbsync.ready.set() if old[1] else None
        dbsync.home.clear()


def test_half_answering_nba_isnt_trusted():
    """NBA.com answers the small test but not the games: ESPN has to be read."""
    conn = sqlite3.connect(":memory:")
    names = ("no_network", "nba_reachable", "_from_nba")
    old = [getattr(refresh, n) for n in names] + [boxscores.refresh]
    refresh.no_network, refresh.nba_reachable, refresh._from_nba = lambda: False, lambda: True, lambda c: False
    boxscores.refresh = lambda c: 5
    try:
        assert refresh.run(conn)["source"] == "espn"
        assert not refresh._nba["ok"]          # and it isn't asked again while the stories are built
    finally:
        for n, v in zip(names, old):
            setattr(refresh, n, v)
        boxscores.refresh = old[-1]


def test_bad_download_keeps_the_old_one():
    tmp = Path(tempfile.mkdtemp())
    _db(tmp / "courtside.db", 3)
    _db(tmp / "empty.db", 0)
    good = dbsync.pack(tmp / "empty.db", tmp / "empty.gz").read_bytes()
    (tmp / "cut.gz").write_bytes(good[:len(good) // 2])
    for name in ("empty.gz", "cut.gz", "missing.gz"):
        try:
            dbsync.sync(tmp / "courtside.db", lambda: None, url=(tmp / name).as_uri())
        except Exception:
            pass
        else:
            raise AssertionError(name)
    assert sqlite3.connect(tmp / "courtside.db").execute("SELECT COUNT(*) FROM games").fetchone() == (3,)
    assert not (tmp / "courtside.new").exists()


def test_questions_have_their_own_database():
    tmp = Path(tempfile.mkdtemp())
    _db(tmp / "courtside.db", 1, ["CREATE TABLE asked_questions (key TEXT PRIMARY KEY, question TEXT, asks INTEGER, last_asked TEXT)",
                                 "INSERT INTO asked_questions VALUES ('who', 'Who', 4, '2026-12-01')"])
    conn = popular.connect(tmp / "courtside.db")
    assert popular.popular(conn, n=1) == ["Who"]      # carried over from the old place
    conn.close()
    assert (tmp / "site.db").exists()


def _serve(env, paths):
    """{path: (status, body)} from a real server process started with env."""
    import json
    import socket
    import subprocess
    import time
    import urllib.error
    import urllib.request
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    clean = {k: v for k, v in os.environ.items() if not k.startswith("COURTSIDE_")}
    proc = subprocess.Popen([sys.executable, "server.py", "--no-warm", "--port", str(port)], cwd=ROOT,
                            env={**clean, **env}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    out = {}
    try:
        for path in paths:
            for _ in range(100):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=20) as r:
                        out[path] = r.status, json.load(r)
                    break
                except urllib.error.HTTPError as e:
                    out[path] = e.code, json.load(e)
                    break
                except urllib.error.URLError:
                    time.sleep(0.2)         # still starting
    finally:
        proc.kill()
        proc.wait()
    return out


def test_no_database_is_an_error_not_a_dropped_connection():
    got = _serve({"COURTSIDE_OFFLINE": "1", "COURTSIDE_DB": str(Path(tempfile.mkdtemp()) / "none.db")},
                 ["/api/standings", "/api/primes"])
    assert all("error" in body for _, body in got.values()) and got["/api/standings"][0] == 500, got


class _Reply:
    """Enough of a request to see what the server sends back."""
    def __init__(self, path, **headers):
        import io
        import server
        self.sent, self.wfile, self.path = {}, io.BytesIO(), path
        self.headers = {k.replace("_", "-"): v for k, v in headers.items()}
        for name in ("_page", "_json", "_route"):
            setattr(self, name, getattr(server.Handler, name).__get__(self))

    def send_response(self, status):
        self.status = status

    def send_header(self, k, v):
        self.sent[k] = v

    def end_headers(self):
        pass


def test_the_page_is_small_and_sent_once():
    import gzip
    page = (ROOT / "web" / "index.html").read_bytes()
    plain, zipped = _Reply("/"), _Reply("/", Accept_Encoding="gzip, br")
    plain._route(), zipped._route()
    assert plain.wfile.getvalue() == page and "Content-Encoding" not in plain.sent
    body = zipped.wfile.getvalue()
    assert gzip.decompress(body) == page and len(body) < len(page) / 3 and zipped.sent["Content-Length"] == str(len(body))
    again = _Reply("/", If_None_Match=zipped.sent["ETag"])
    again._route()
    assert again.status == 304 and not again.wfile.getvalue()
    stale = _Reply("/", If_None_Match='W/"old"')
    stale._route()
    assert stale.status == 200


def test_big_bodies_are_kept_compressed_until_they_change():
    import gzip
    import server
    server._PACKED.clear()
    for body in ({"x": ["a"] * 2000}, {"x": ["b"] * 2000}):
        for _ in range(2):
            r = _Reply("/api/primes", Accept_Encoding="gzip")
            r._json(200, body, keep="t")
            assert json.loads(gzip.decompress(r.wfile.getvalue())) == body
        plain = _Reply("/api/primes")
        plain._json(200, body, keep="t")
        assert json.loads(plain.wfile.getvalue()) == body and "Content-Encoding" not in plain.sent
    server._PACKED.clear()


def test_suggested_comparisons_are_ready_before_the_database():
    import server
    was = dbsync.ready.is_set()
    dbsync.ready.clear()
    try:
        server.COMPARED[("1", "career", "2", "career")] = {"type": "shot_compare"}
        for query in ("a=1&as=career&b=2&bs=career", "a=1&b=2"):
            r = _Reply("/api/shot_compare?" + query)
            r._route()
            assert r.status == 200 and json.loads(r.wfile.getvalue()) == {"type": "shot_compare"}
        r = _Reply("/api/shot_compare?a=1&as=2015-16&b=2&bs=career")
        r._route()
        assert r.status == 503
        server._forget()
        assert not server.COMPARED, "new data drops them"
    finally:
        server.COMPARED.clear()
        if was:
            dbsync.ready.set()


def test_render_needs_no_settings():
    # the published database isn't reachable from the test: it says it's waking up, and answers at once
    got = _serve({"RENDER": "true", "COURTSIDE_DB": str(Path(tempfile.mkdtemp()) / "none.db"),
                  "COURTSIDE_DB_URL": "http://127.0.0.1:9/none.gz"}, ["/api/status", "/api/ask?q=hi"])
    assert got["/api/status"] == (200, {"ready": False, "data_through": None, "behind": False}), got
    assert got["/api/ask?q=hi"][0] == 503, got
    yaml = (ROOT / "render.yaml").read_text()
    import re
    source = (ROOT / "server.py").read_text()
    for name, value in re.findall(r'^    "(COURTSIDE_\w+)": "([^"]+)"', source, re.M):
        assert name in yaml and value in yaml, name      # the two lists agree


def _request(*lines):
    """A request with these header lines, read as the server reads them."""
    import http.client
    import io

    class Request:
        headers = http.client.parse_headers(io.BytesIO("".join(f"{x}\r\n" for x in (*lines, "")).encode()))
        client_address = ("10.0.0.1", 0)
    return Request


def test_a_faked_forwarded_address_changes_nothing():
    try:
        for name in ("X-Forwarded-For", "x-forwarded-for"):
            os.environ["COURTSIDE_TRUST_PROXY"] = name
            for lines in (["X-Forwarded-For: 2.2.2.2"], ["X-Forwarded-For: 9.9.9.9, 2.2.2.2"], ["X-Forwarded-For: 8.8.8.8, 7.7.7.7,2.2.2.2"],
                          ["X-Forwarded-For: 9.9.9.9", "X-Forwarded-For: 2.2.2.2"]):      # a line of the visitor's own first
                assert ratelimit.client_ip(_request(*lines)) == "2.2.2.2", lines
            assert ratelimit.client_ip(_request("X-Forwarded-For: ")) == "10.0.0.1"
            assert ratelimit.client_ip(_request()) == "10.0.0.1"
        limits = ratelimit.Limiter({"ask": [(20, 60)]}, clock=lambda: 0)
        allowed = sum(limits.check("ask", ratelimit.client_ip(_request(f"X-Forwarded-For: 9.9.9.{i}, 2.2.2.2"))) is None for i in range(100))
        assert allowed == 20, allowed
    finally:
        del os.environ["COURTSIDE_TRUST_PROXY"]


def test_workers():
    import server
    before, had = server.memory.LIMIT_MB, os.environ.pop("COURTSIDE_WORKERS", None)
    try:
        for limit, setting, want in ((0, None, 8), (1024, None, 1), (1024, "3", 3), (0, "3", 3), (1024, "", 1), (1024, "0", 1), (1024, "many", 1)):
            server.memory.LIMIT_MB = limit
            os.environ.pop("COURTSIDE_WORKERS", None)
            if setting is not None:
                os.environ["COURTSIDE_WORKERS"] = setting
            assert server._workers() == want, (limit, setting, server._workers())
    finally:
        server.memory.LIMIT_MB = before
        os.environ.pop("COURTSIDE_WORKERS", None)
        if had is not None:
            os.environ["COURTSIDE_WORKERS"] = had


def test_coach_tables_survive_a_clear():
    """Another question can drop the kept tables at any moment."""
    from engine import coaches, handlers
    load, connect = coaches.load, handlers._connect
    import contextlib

    class Forgetful(dict):
        def __setitem__(self, k, v):            # cleared the moment it's filled
            pass
    kept = handlers._COACH_CACHE
    try:
        coaches.load, handlers._connect, handlers._COACH_CACHE = (lambda conn: ("cg", "st")), (lambda: contextlib.nullcontext()), Forgetful()
        assert handlers._coach_frames() == ("cg", "st")
    finally:
        coaches.load, handlers._connect, handlers._COACH_CACHE = load, connect, kept


def test_named_proxy_header():
    Request = _request("CF-Connecting-IP: 1.1.1.1", "Fly-Client-IP: fake", "X-Forwarded-For: fake, 2.2.2.2")
    try:
        os.environ["COURTSIDE_TRUST_PROXY"] = "CF-Connecting-IP"
        assert ratelimit.client_ip(Request) == "1.1.1.1"
        os.environ["COURTSIDE_TRUST_PROXY"] = "Not-Sent"
        assert ratelimit.client_ip(Request) == "2.2.2.2"
    finally:
        del os.environ["COURTSIDE_TRUST_PROXY"]
    assert ratelimit.client_ip(Request) == "10.0.0.1"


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
