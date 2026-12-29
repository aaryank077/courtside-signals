"""Local web app for courtside-signals. Uses only Python's standard library.

    venv/bin/python server.py            # then open http://localhost:8000
    venv/bin/python server.py --port 9000
    venv/bin/python server.py --no-llm   # rules only, never call a model
    venv/bin/python server.py --no-warm  # don't precompute the home page in the background

When ANTHROPIC_API_KEY is set (or COURTSIDE_MODEL names an ollama/ model),
questions the rules can't answer, or answered while skipping words, go to the
LLM text-to-SQL fallback (engine.llm_sql.ask_hybrid). Otherwise rules only.

Routes:
    GET /                  the search page (web/index.html)
    GET /api/ask?q=...     JSON: {question, category, source, answer, analysis, columns,
                                  rows, chart, season, sql, model, fallback}
    GET /api/popular       JSON: {questions}: the most-asked, for the search placeholder
    GET /api/previews      JSON: previews of today's and tomorrow's games (engine/preview.py)
    GET /api/leaders       JSON: one leaderboard (?stat=&who=players|teams&scope=season|career&per=game|total)
    GET /api/leaders/catalog  JSON: the stats a leaderboard can show (for the searchable picker)
    GET /api/primes        JSON: stars' seasons in pieces, for the best-primes formula
    GET /api/box           JSON: a game's full box score, live or finished (?id=game id; engine/box.py)
    GET /api/results       JSON: games finished today or yesterday
    GET /api/pages         JSON: every team, and every star with a page (engine/pages.py)
    GET /api/team          JSON: one team's page (?id=SAS)
    GET /api/player        JSON: one player's page (?id=1641705)
    GET /api/shot_players  JSON: players since 1996-97, for the shot-comparison picker
    GET /api/shot_compare  JSON: two players' shooting (?a=id&as=season|career&b=id&bs=...)
    GET /api/standings     JSON: East and West standings (record, games back, last 10, streak, margin)
    GET /api/status        JSON: {ready, data_through, behind}: how current the stats are
    GET /api/live          JSON: today's live scores (ESPN, shared 10-second cache; engine/live.py)
    GET /api/editorial     JSON: this week's questions and the editor's notes (engine/desk.py)
    GET /desk              the editor's desk (web/desk.html), only with COURTSIDE_DESK_PASSWORD set
    GET, POST /api/desk/...  JSON: what the desk reads and saves, once signed in
    POST /api/internal/check, /api/internal/questions   JSON: for the private desk (courtside-desk),
                           only with "Authorization: Bearer <DESK_API_KEY>"; a 404 for anyone else
"""

import gzip
import hashlib
import hmac
import json
import math
import os
import re
import sys
import threading
import time
import traceback
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

# Render sets RENDER=true. A service made there by hand doesn't read render.yaml,
# so these are the same settings; one set in Render's dashboard still wins.
RENDER_SETTINGS = {
    "COURTSIDE_DB_URL": "https://github.com/aaryank077/courtside-signals/releases/download/data/courtside.db.gz",
    "COURTSIDE_NO_NBA": "1",
    "COURTSIDE_RATE_LIMIT": "1",
    "COURTSIDE_TRUST_PROXY": "CF-Connecting-IP",
    "COURTSIDE_MEMORY_MB": "512",
}
if os.environ.get("RENDER"):
    for _name, _value in RENDER_SETTINGS.items():
        os.environ.setdefault(_name, _value)

from engine import dbsync, desk, desk_store, editorial, memory, popular, prepared, scheduled
from engine.fetch import no_network
from engine.handlers import plain_season
from engine.llm_sql import MODEL, ask_hybrid, llm_available, llm_usable
from engine.parser import ask
from engine.ratelimit import LIMITS, Limiter, client_ip
from engine.snapshots import Snapshot, start_warmer
from engine.vocab import CURRENT_SEASON

USE_LLM = "--no-llm" not in sys.argv and llm_available()

def _db():
    import sqlite3
    from engine import handlers
    return sqlite3.connect(handlers.DB_PATH, timeout=60)


def _site_db():
    from engine import handlers
    return popular.connect(handlers.DB_PATH)


def _build_findings():
    from engine.findings import findings
    with _db() as conn:
        return findings(conn)


def _build_signals(sort="hot", limit=25):
    from engine.discourse import fetch_signals
    return fetch_signals(sort=sort, limit=limit)


def _build_projections():
    from engine import projections as P
    with _db() as conn:
        return P.build(conn, progress=print)


def _refresh_games():
    """Daily: this season's new games (engine/refresh.py), so a question never
    fetches anything itself. With COURTSIDE_DB_URL the database arrives
    already updated and only the team logos are needed."""
    from engine import refresh, schedule
    if dbsync.URL:
        schedule.logos(say=lambda *_: None)   # 30 files, once per disk
        return {"refreshed": False}
    with _db() as conn:
        result = refresh.run(conn)
    if result["source"] is None and not no_network():
        raise RuntimeError("no stats source could be reached; will try again")
    if result["games"]:
        _forget()
    return {"refreshed": bool(result["games"])}


def _new_day(saved_at):
    """Whether 5 a.m. Eastern has passed since: every game is over by then, and
    a server's own midnight (UTC) falls in the middle of the evening's games."""
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo
    day = lambda t: (datetime.fromtimestamp(t, ZoneInfo("America/New_York")) - timedelta(hours=5)).date()
    return day(saved_at) != day(time.time())


_PACKED = {}          # name -> (body, that body gzipped): big ones aren't compressed again for every visitor
_PAGE = {}            # the page itself: {"at": when it changed, "body", "gzip", "tag"}
COMPARED = {}         # (player, season, player, season) -> the shot comparison
COMPARED_MAX = 200
_LEADERS_CACHE = {}   # (stat, who, scope, per) -> (built at, board); boards are rebuilt after 10 minutes


def _forget():
    """Drop everything remembered from the old data after it changes."""
    from engine import frames, handlers, parser, roster
    frames.clear()
    MEMO.clear()
    _LEADERS_CACHE.clear()
    _PACKED.clear()
    COMPARED.clear()
    from engine import box
    box.forget()
    handlers._COACH_CACHE.clear()
    roster._cache.update(ts=0.0, current=None)
    for f in vars(parser).values():
        if hasattr(f, "cache_clear"):
            f.cache_clear()


NIGHTLY = {"power_rankings", "award_race", "season_wins"}    # too slow to work out again after every game
_added = {"games": 0}       # games this server added itself since the database arrived (engine/fresh.py)


def _pending(live=None):
    """Whether finished games are waiting to be added. Without `live`, by what's already known."""
    from engine import fresh, live as L
    if no_network() or not dbsync.ready.is_set():
        return False
    with _db() as conn:
        return bool(fresh.pending(conn, L._cache["games"] if live is None else live))


def _catch_up():
    """Add the finished games that are missing, then drop only what they changed.
    One at a time: whoever asks meanwhile waits for the same update."""
    from engine import fresh, handlers, live as L, roster, team_facts
    done = 0
    if no_network() or not dbsync.ready.is_set():
        return {"added": 0, "retry": None}
    with fresh.lock:
        live = L.scores()
        with _db() as conn:
            wanted = fresh.pending(conn, live)
        if wanted:
            try:
                got = fresh.add(handlers.DB_PATH, wanted)
            except Exception:
                traceback.print_exc()
                got = {"games": 0}
            done = got["games"]
        if done:
            try:
                fresh.injuries(handlers.DB_PATH)
            except Exception:
                traceback.print_exc()
            _added["games"] += done
            changed = {("page", "player", str(p)) for p in got["players"]}
            for k in list(_LEADERS_CACHE):
                # kept: what the nightly models said, careers' prime seasons, and pages of players who didn't play
                if k in ("context", "shot_players", "primes", "pages", "home_status") or isinstance(k, tuple) and k[:2] == ("page", "player") and k not in changed:
                    continue
                _LEADERS_CACHE.pop(k, None)
            MEMO.clear()
            handlers._COACH_CACHE.clear()
            roster._cache.update(ts=0.0, current=None)
            with _db() as conn:
                team_facts.box(conn)            # the one slow read, before anyone waits on it
            memory.trim()
            print(f"  [fresh] added {done} finished games", flush=True)
        with _db() as conn:
            return {"added": done, "retry": fresh.retry_in(conn, live)}


FOREVER = float("inf")      # built with the data, so good until the data changes


def _adopt(path):
    """Take over the results published with the data: the home page's, and the
    Leaders tab's first screen (_first_screen)."""
    for name, (data, saved_at) in dbsync.shipped(path).items():
        if name in SNAPSHOTS:
            SNAPSHOTS[name].adopt(data, saved_at, pin=name != "signals")   # headlines keep coming all day
        elif name == "standings":
            _LEADERS_CACHE[name] = (FOREVER, data)
        elif name == "scoring":
            _LEADERS_CACHE[SCORING] = (FOREVER, data)
        elif name == "shot_players":
            _LEADERS_CACHE[name] = (FOREVER, data)
        elif name in ("primes", "pages"):
            _LEADERS_CACHE[name] = (FOREVER, data)
        elif name == "page_bodies":
            _LEADERS_CACHE.update({("page", kind, key): (FOREVER, body) for kind, key, body in data})
        elif name == "shot_ideas":
            COMPARED.update({tuple(pair): body for pair, body in data})
        elif name == "status" and not dbsync.ready.is_set():
            _LEADERS_CACHE["home_status"] = (FOREVER, data)


def _new_database():
    """After a published database is swapped in (engine/dbsync.py)."""
    from engine import handlers
    _forget()
    _added["games"] = 0
    _adopt(handlers.DB_PATH)
    memory.release()
    # ready for the first answer's follow-ups, rather than worked out while someone waits
    threading.Thread(target=_context, daemon=True, name="next-questions").start()


def _new_home():
    """After the small file is in, before the full database is."""
    from engine import handlers
    _adopt(dbsync.home_path(handlers.DB_PATH))


SCORING = ("pts", "players", "season", "game")      # the scoring race on the Leaders tab


def _first_screen():
    """What the Leaders tab and the shot tool open with, and how current the data is: computed by
    the daily job and published, so the page has them at once."""
    from engine import leaders, primes, refresh, shots
    index = _page_index()
    # every team, and the stars playing this season: the greats' pages are worked out when opened
    bodies = [["team", t, _page_of("team", t)] for t, _ in index["teams"]] + [["player", str(i), _page_of("player", i)] for i, _, team in index["stars"] if team]
    with _db() as conn:
        return {"pages": index, "page_bodies": [b for b in bodies if b[2]], "primes": primes.payload(conn), "shot_players": shots.shot_players(conn), "standings": leaders.standings(conn), "scoring": leaders.board(conn, *SCORING),
                "status": {"data_through": refresh.data_through(conn)}, "shot_ideas": _shot_ideas(conn)}


def _shot_ideas(conn):
    """The shot tool's suggested pairs (SC_IDEAS on the page), compared:
    [[[player, season, player, season], comparison]]. One without a chart is left out."""
    from engine import roster, shots
    listed = re.search(r"const SC_IDEAS = (\[.*?\]);", (WEB_DIR / "index.html").read_text(), re.S)
    people, out = {p["full_name"]: p for p in roster.get_players()}, []
    for a, a_season, b, b_season in json.loads(listed.group(1)) if listed else []:
        if a not in people or b not in people:
            continue
        side = lambda name, season: (people[name], None if season == "career" else season)
        try:
            body = shots.compare(conn, side(a, a_season), side(b, b_season))
        except shots.NoShots:
            continue
        out.append([[str(people[a]["id"]), a_season, str(people[b]["id"]), b_season], body])
    return out


def _while_loading(path, question=None):
    """(status, body) for a request that arrives before the full database: from
    the small file where it can be, else a 503 the page retries."""
    from engine import handlers
    if dbsync.home.is_set():
        if path in ("/api/findings", "/api/signals", "/api/projections", "/api/previews"):
            data = SNAPSHOTS[path.rsplit("/", 1)[1]].data
            if data is not None:
                return 200, (_soon(data) if path == "/api/previews" else
                             scheduled.merge(data) if path == "/api/findings" else
                             _with_desk(data) if path == "/api/projections" else editorial.headlines(data))
        name = path.rsplit("/", 1)[1]
        if name in ("standings", "shot_players", "primes", "pages") and name in _LEADERS_CACHE:
            return 200, _LEADERS_CACHE[name][1]
        if path == "/api/ask" and question:
            from engine import pages
            page = pages.named(question)
            if page and ("page", page["kind"], str(page["id"])) in _LEADERS_CACHE:
                return 200, {"question": question, "category": "page", "source": "rules", "page": page}
            body = prepared.lookup(dbsync.home_path(handlers.DB_PATH), question)
            if body:
                body["related"] = related_story(body)
                body["question"] = question
                return 200, body
    return 503, {"error": "Courtside is waking up and loading its stats. Try again in a few seconds."}


def _status():
    from engine import refresh
    if not dbsync.ready.is_set():
        known = _LEADERS_CACHE.get("home_status")
        return {"ready": False, "data_through": known[1]["data_through"] if known else None, "behind": False}
    hit = _LEADERS_CACHE.get("status")
    if not hit or time.time() - hit[0] > 600:
        with _db() as conn:
            hit = _LEADERS_CACHE["status"] = (time.time(), {"ready": True, "data_through": refresh.data_through(conn), "behind": refresh.behind(conn)})
    return {**hit[1], "pending": _pending()}


PREVIEW_DAYS = 2        # shown on the home page
PREVIEW_DAYS_SHIPPED = 4   # built by the daily job, so a missed day still has games to show


def _build_previews(days=PREVIEW_DAYS + 1):
    """Previews of the next few days' games (engine/preview.py)."""
    from engine import preview
    with _db() as conn:
        return preview.previews(conn, days=days)


def _soon(games, now=None):
    """The previews to show now: today's and tomorrow's games (US Eastern),
    without any from an earlier day than the previews were built for."""
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo
    eastern = ZoneInfo("America/New_York")
    day = lambda s: datetime.fromisoformat(str(s).replace("Z", "+00:00")).astimezone(eastern).date()
    today = datetime.fromtimestamp(now or time.time(), eastern).date()
    return [g for g in games or [] if today <= day(g["start_utc"]) < today + timedelta(days=PREVIEW_DAYS)]


# Everything the home page and Projections tab show is precomputed: served from
# memory or cache/*.json at once and rebuilt in the background before it goes
# stale (engine/snapshots.py). Requests never wait on the work.
SNAPSHOTS = {
    "games": Snapshot("games", _refresh_games, ttl=24 * 3600, stale=_new_day),
    "findings": Snapshot("findings", _build_findings, ttl=30 * 60),
    "signals": Snapshot("signals", _build_signals, ttl=60 * 60),
    "projections": Snapshot("projections", _build_projections, ttl=24 * 3600, stale=_new_day),
    "previews": Snapshot("previews", _build_previews, ttl=24 * 3600, stale=_new_day),
}


def _get_findings():
    return scheduled.merge(SNAPSHOTS["findings"].get(wait=60))


def _get_projections():
    return _with_desk(SNAPSHOTS["projections"].get()) or {"status": "building"}


def _with_desk(projections):
    """The projections with the editor's intro and notes on the power rankings."""
    power = (projections or {}).get("power")
    shown = desk.apply(power)
    return projections if shown is power else {**projections, "power": shown}


def _get_signals(sort="hot", limit=25):
    if (sort, limit) == ("hot", 25):
        return editorial.headlines(SNAPSHOTS["signals"].get(wait=20) or [])
    return _build_signals(sort=sort, limit=limit)  # other views aren't on the home page

WEB_DIR = Path(__file__).resolve().parent / "web"


def _plain(value):
    """numpy / pandas values -> JSON-safe Python values."""
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _table_json(table):
    if table is None or table.empty:
        return [], []
    return ([str(c) for c in table.columns],
            [[_plain(v) for v in row] for row in table.itertuples(index=False)])


def _fmt(value):
    if isinstance(value, float):
        return f"{value:,.3f}".rstrip("0").rstrip(".") if abs(value) < 1 else f"{value:,.1f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def llm_headline(columns, rows):
    """A one-line answer from the rows an LLM query returned."""
    if len(rows) == 1 and len(columns) == 1:
        return _fmt(rows[0][0])
    first = ", ".join(f"{c}: {_fmt(v)}" for c, v in zip(columns, rows[0]))
    if len(rows) == 1:
        return first
    return f"Top result: {first}"


PLAYER_COLUMNS = ("player", "player_name", "name")
MAX_FACES = 2


def answer_players(result):
    """[{name, id}] for the players an answer is about: those named in the
    question, or else the top row of a league-wide table (exact names only, so
    a wrong face never shows). Ids give headshots in the web app."""
    params = result.get("params") or {}
    names = params.get("players") or ([params["player"]] if params.get("player") else [])
    exact_only = False
    holder = (result.get("data") or {}).get("holder")
    if not names and holder:
        # record chases: the record holder, not whichever challenger tops the table
        names, exact_only = [holder], True
    table = result.get("table")
    recent = (result.get("data") or {}).get("recent")
    if not names and result.get("category") == "big_game" and isinstance(recent, list) and recent:
        # big games: who has the line this season
        counts = {}
        for game in recent:
            counts[game["player_name"]] = counts.get(game["player_name"], 0) + 1
        names, exact_only = sorted(counts, key=counts.get, reverse=True), True
    elif not names and table is not None and len(table):
        col = next((c for c in table.columns if c.lower() in PLAYER_COLUMNS), None)
        if col:
            names, exact_only = [str(table.iloc[0][col])], True
    out = []
    for name in names[:MAX_FACES]:
        if exact_only:
            from engine import roster
            found = [p for p in roster.get_players() if p["full_name"].lower() == name.lower()]
            player = found[0] if len(found) == 1 else None
        else:
            try:
                from engine.handlers import _resolve_player
                player = _resolve_player(name)
            except Exception:
                player = None
        if player:
            out.append({"name": player["full_name"], "id": player["id"]})
    return out


def related_story(result):
    """A current story about this answer's team or players ("what are the
    Hornets good at?" -> the Hornets story), from the findings in memory."""
    params = result.get("params") or {}
    keys = {params.get("team"), params.get("opponent"), params.get("player"), *(params.get("players") or [])}
    keys.discard(None)
    if not keys:
        return None
    stories = scheduled.merge(SNAPSHOTS["findings"].data)
    for f in stories:
        if f.get("article") and keys & set(f.get("subjects") or []):
            return {"id": f["id"], "title": f["title"], "kicker": f.get("kicker")}
    return None


def rules_json(question, result):
    columns, rows = _table_json(result.get("table"))
    return {
        "question": question,
        "category": result["category"],
        "source": "rules",
        "params": result.get("params", {}),
        "answer": result["answer"],
        "analysis": result.get("analysis") or "",
        "season": CURRENT_SEASON,
        "columns": columns,
        "rows": rows,
        "chart": (result.get("data") or {}).get("chart"),
        "nearby": (result.get("data") or {}).get("nearby"),
        "box": (result.get("data") or {}).get("box"),
        "method": (result.get("data") or {}).get("method"),
        "story": (result.get("data") or {}).get("story"),
        "game": (result.get("data") or {}).get("game"),
        "leaders": (result.get("data") or {}).get("leaders"),
        "fallback": result.get("fallback"),
        "players": answer_players(result) if result.get("category") != "unknown" else [],
        "related": related_story(result) if result.get("category") != "unknown" else None,
    }


def _workers():
    """How many new questions are worked out at once: COURTSIDE_WORKERS, or one
    where memory is limited (two at once need twice the memory, and on a fraction
    of a processor neither finishes sooner), or eight."""
    try:
        n = int(os.environ.get("COURTSIDE_WORKERS") or 0)
    except ValueError:
        n = 0
    return n if n > 0 else 1 if memory.LIMIT_MB else 8


MEMO = prepared.Memo()
_work = threading.BoundedSemaphore(_workers())


def answer(question, visitor=None):
    """The answer to send: prepared by the daily job, given before, or worked
    out now. The related story is always today's."""
    from engine import handlers, pages
    page = pages.named(question)
    if page and _has_page(page):        # the page itself is worked out when it's opened
        return {"question": question, "category": "page", "source": "rules", "page": page}
    body = prepared.lookup(handlers.DB_PATH, question) if dbsync.URL else None
    if body and _added["games"] and body.get("category") not in NIGHTLY:
        body = None                     # from before tonight's games
    body = body or MEMO.get(question)
    if body is None:
        with _work:
            body = MEMO.get(question)       # someone else asked while this one waited
            if body is None:
                version = MEMO.version
                try:
                    body = answer_json(question, visitor)
                finally:
                    memory.trim()
                if body.get("source") == "rules" and body.get("category") != "unknown" and not body.get("fallback"):
                    MEMO.put(question, body, version)
    if body.get("source") == "rules" and body.get("category") != "unknown":
        body["related"] = related_story(body)
    body["question"] = question
    return with_next(body)


_context_lock = threading.Lock()


def _context():
    """This season at a glance (engine/next_questions.py), worked out once per database."""
    from engine import next_questions
    with _context_lock:
        hit = _LEADERS_CACHE.get("context")
        if not hit:
            try:
                with _db() as conn:
                    hit = (FOREVER, next_questions.context(conn, SNAPSHOTS["projections"].data))
            except Exception:
                traceback.print_exc()
                hit = (FOREVER, None)
            _LEADERS_CACHE["context"] = hit
        return hit[1]


def with_next(body):
    """The answer with a few questions to ask next. The prepared ones carry theirs."""
    if "next" not in body:
        from engine import next_questions
        try:
            body["next"] = next_questions.suggest(body, _context())
        except Exception:               # an answer never fails over its follow-ups
            traceback.print_exc()
            body["next"] = []
    return body


def _page_of(kind, key):
    """A team's or a star's page (engine/pages.py), with what the daily models say
    about them and what to ask. Kept until the data changes."""
    from engine import next_questions, pages
    hit = _LEADERS_CACHE.get(("page", kind, str(key)))
    if hit:
        return hit[1]
    c, pr = _context(), SNAPSHOTS["projections"].data
    with _db() as conn:
        pr = pr or next_questions.stored(conn)
        body = pages.team(conn, key) if kind == "team" else pages.player(conn, key)
    if body and kind == "team":
        body["power"] = next(({"rank": t["rank"], "strength": t["strength"], "metrics": t["metrics"]} for t in (pr.get("power") or {}).get("teams", []) if t["team"] == key), None)
        w = next((t for t in (pr.get("wins") or {}).get("teams", []) if t["team"] == key), None)
        body["wins"] = {"wins": w["wins"], "low": w["low"], "high": w["high"]} if w else None
        body["ask"] = next_questions.pick(next_questions.for_team(key, c), n=6) if c else []
    elif body:
        body["awards"] = [{"id": r["id"], "name": r["name"], "rank": p["rank"], "points": p.get("points")}
                          for r in (pr.get("awards") or {}).get("races", []) for p in r["players"] if p["player_id"] == int(key)]
        body["ask"] = next_questions.pick(next_questions.for_player(body["name"], c), n=6) if c else []
    if body:
        _LEADERS_CACHE[("page", kind, str(key))] = (FOREVER, body)
    return body


def _has_page(page):
    if page["kind"] == "team" or ("page", "player", str(page["id"])) in _LEADERS_CACHE:
        return True
    with _db() as conn:
        return conn.execute("SELECT 1 FROM games WHERE player_id = ? LIMIT 1", (page["id"],)).fetchone() is not None


def _page_index():
    from engine import pages
    hit = _LEADERS_CACHE.get("pages")
    if not hit:
        with _db() as conn:
            hit = _LEADERS_CACHE["pages"] = (FOREVER, pages.index(conn))
    return hit[1]


def answer_json(question, visitor=None):
    if not USE_LLM or (visitor is not None and not LIMITS.ai_allowed(visitor)):
        return rules_json(question, ask(question))  # no AI, or this visitor's AI quota is used up
    result = ask_hybrid(question)
    if result["source"] != "rules" and visitor is not None:
        LIMITS.charge_ai(visitor)
    if result["source"] == "rules":
        return rules_json(question, result)
    if not llm_usable(result):
        # the LLM couldn't answer either: show the rules' reply and hints
        out = rules_json(question, result["rules"])
        out.update(source="rules", fallback=result["fallback"])
        return out
    base = {"question": question, "category": "llm", "source": "llm", "params": {}, "players": [], "analysis": "",
            "season": CURRENT_SEASON, "chart": None, "method": None, "sql": result["sql"], "model": result["model"],
            "fallback": result["fallback"]}
    if result["status"] == "cannot_answer":
        return {**base, "answer": f"That isn't in this data: {result['reason']}",
                "columns": [], "rows": [], "declined": True}
    rows = [[_plain(v) for v in r] for r in result["rows"]]
    return {**base, "answer": plain_season(llm_headline(result["columns"], rows)),
            "columns": result["columns"], "rows": rows,
            "truncated": result.get("truncated", False)}


DESK_COOKIE = "courtside_desk"
DESK_LOGINS = Limiter({"desk": [(8, 600)], "desk_all": [(60, 3600)]})     # always on, unlike LIMITS
DESK_MAX = 100_000      # bytes in one save


def _desk_week(qs):
    ahead = 1 if (qs.get("week") or [""])[0] == "next" else 0
    return desk.monday(ahead=ahead)


def desk_read(what, qs):
    """One of the desk's screens, or None if there's no such thing."""
    from engine import desk_room as R
    if what == "home":
        doc = desk_store.STORE.get()
        return {"permanent": desk_store.permanent(), "week": desk.monday(), "next": desk.monday(ahead=1), "limits": desk.LIMITS, "max_questions": desk.QUESTIONS,
                "questions": {w: (doc.get("questions") or {}).get(w) or {} for w in (desk.monday(), desk.monday(ahead=1))},
                "notes": [{**n, "state": desk.note_state(n)} for n in doc.get("notes") or []], "posts": doc.get("posts") or []}
    if what == "check":
        q = (qs.get("q") or [""])[0].strip()[:desk.LIMITS["question"]]
        if not q:
            raise desk_store.DeskError("Type a question first.")
        if not R.answerable(q):
            return {"ok": False, "error": "The site can't answer that as written. Try naming the player or team and the stat."}
        body = answer(q)
        good = body.get("category") == "page" or body.get("source") == "rules" and body.get("category") != "unknown"
        return {"ok": bool(good), "q": q, "answer": body.get("answer") or f"Opens the page for {q}."} if good else {"ok": False, "error": body.get("answer") or "The site can't answer that."}
    if what not in ("rankings", "matchups", "suggestions"):
        return None
    with _db() as conn:
        if what == "rankings":
            return {"rankings": R.rankings(conn)}
        if what == "matchups":
            return {"games": R.matchups(conn)}
        site = _site_db()
        try:
            asked = popular.asked(site)
        finally:
            site.close()
        return {"suggestions": R.suggestions(conn, _desk_week(qs), _context(), SNAPSHOTS["signals"].data, asked)}


def desk_save(what, given):
    """One change from the desk, or None if there's no such thing."""
    publish = given.get("publish") is True
    if what in ("rankings", "questions"):
        if given.get("take_down"):
            out = desk.unpublish_week(what, given.get("monday"))
        else:
            if what == "questions" and publish:
                for x in given.get("draft") or []:
                    if not desk_read("check", {"q": [str(x.get("q") or "")]})["ok"]:
                        raise desk_store.DeskError(f"The site can't answer \u201c{x.get('q')}\u201d. Change it or take it out.")
            out = desk.save_week(what, given, publish)
        return out
    if what == "notes":
        n = desk.save_note(given, publish)
        return {**n, "state": desk.note_state(n)}
    if what == "posts":
        from engine import desk_room as R
        return R.add_posts(given.get("text"), _context())
    if what == "delete":
        desk.delete(given.get("kind"), given.get("id"))
        return {"ok": True}
    return None


def desk_ask(what, given):
    """The private desk's two questions, or None if there's no such thing. Rules only:
    no AI, and nothing here counts as a visitor asking."""
    from engine import desk_room as R, handlers, pages
    if what == "questions":
        text = str(given.get("text") or "")[:2000].strip()
        questions, teams, players = R.questions_from(text.split("\n")[0][:300], text, _context()) if text else ([], [], [])
        return {"questions": questions, "teams": teams, "players": players}
    if what != "check":
        return None
    q = re.sub(r"\s+", " ", str(given.get("q") or "")).strip()[:desk.LIMITS["question"]]
    if not q or not R.answerable(q):
        return {"ok": False, "error": "The site can't answer that as written. Try naming the player or team and the stat."}
    page = pages.named(q)
    if page and _has_page(page):
        return {"ok": True, "q": q, "answer": f"Opens the page for {q}."}
    body = (prepared.lookup(handlers.DB_PATH, q) if dbsync.URL else None) or MEMO.get(q)
    if not body:
        with _work:
            try:
                body = rules_json(q, ask(q))
            finally:
                memory.trim()
    if body.get("source") != "rules" or body.get("category") == "unknown":
        return {"ok": False, "error": body.get("answer") or "The site can't answer that."}
    return {"ok": True, "q": q, "answer": body["answer"]}


PLACES = re.compile(r"/(team|player|box|game|story|season|explore|leaders|projections)(/[^/]*)?/?$")     # the page's own addresses


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def end_headers(self):
        # the page itself is always rechecked (a changed index.html shows up on a
        # plain reload); images and logos can be cached
        path = urlparse(self.path).path
        if path == "/" or path.endswith(".html") or PLACES.match(path):
            self.send_header("Cache-Control", "no-cache")
        elif path.startswith("/img/"):
            self.send_header("Cache-Control", "public, max-age=86400")
        super().end_headers()

    def do_GET(self):
        """Every failure gets a reply: without one the browser sees a dropped connection."""
        self._replied = False
        try:
            self._route()
        except (BrokenPipeError, ConnectionResetError):
            pass                        # the visitor left
        except Exception:
            traceback.print_exc()
            if not self._replied:
                self._json(500, {"error": "Something went wrong loading that."})

    def _route(self):
        url = urlparse(self.path)
        if url.path in ("/", "/index.html") or PLACES.match(url.path):
            return self._page()
        if url.path == "/api/status":
            return self._json(200, _status())
        if url.path == "/api/editorial":
            return self._json(200, desk.public())
        if url.path in ("/desk", "/desk/", "/desk.html"):
            return self._desk_page()
        if url.path.startswith("/api/desk/"):
            return self._desk(url.path.removeprefix("/api/desk/"), parse_qs(url.query))
        if url.path == "/api/shot_compare":
            qs = parse_qs(url.query)
            pair = tuple((qs.get(k) or ["career" if k in ("as", "bs") else ""])[0] for k in ("a", "as", "b", "bs"))
            if pair in COMPARED:        # worked out before, here or by the daily job
                return self._json(200, COMPARED[pair])
        if url.path in ("/api/team", "/api/player"):
            kind, key = url.path[5:], (parse_qs(url.query).get("id") or [""])[0].strip()
            from engine import pages
            known = _LEADERS_CACHE.get("pages") if not dbsync.ready.is_set() else (0, _page_index())
            key = pages.find(kind, key, known[1] if known else None)
            ready = _LEADERS_CACHE.get(("page", kind, key))         # the daily job's, while the database loads
            if not ready and dbsync.ready.is_set():
                body = _page_of(kind, key) if kind == "team" or key.isdigit() else None
                ready = (0, body) if body else None
                if not body:
                    return self._json(404, {"error": "There's no page for that."})
            if ready:
                return self._json(200, {**ready[1], "slug": pages.address(kind, key, known[1] if known else None)})
        if url.path.startswith("/api/") and url.path != "/api/live" and not dbsync.ready.is_set():
            asked = (parse_qs(url.query).get("q") or [""])[0].strip()[:300]
            status, body = _while_loading(url.path, asked)
            return self._json(status, body, headers={"Retry-After": "3"} if status == 503 else None)

        if url.path == "/api/signals":
            qs = parse_qs(url.query)
            sort = (qs.get("sort") or ["hot"])[0]
            try:
                limit = int((qs.get("limit") or ["25"])[0])
            except ValueError:
                limit = 25
            try:
                self._json(200, _get_signals(sort=sort, limit=min(limit, 50)))
            except Exception:
                traceback.print_exc()
                self._json(500, {"error": "Could not fetch Reddit signals."})
            return

        if url.path == "/api/standings":
            hit = _LEADERS_CACHE.get("standings")
            if hit and time.time() - hit[0] < 600:
                return self._json(200, hit[1])
            from engine import leaders
            with _db() as conn:
                body = leaders.standings(conn)
            _LEADERS_CACHE["standings"] = (time.time(), body)
            return self._json(200, body)

        if url.path == "/api/shot_players":
            # everyone since 1996-97, sent once; the picker filters as you type
            hit = _LEADERS_CACHE.get("shot_players")
            if hit and time.time() - hit[0] < 24 * 3600:
                return self._json(200, hit[1], keep="shot_players")
            from engine import shots
            with _db() as conn:
                body = shots.shot_players(conn)
            _LEADERS_CACHE["shot_players"] = (time.time(), body)
            return self._json(200, body, keep="shot_players")

        if url.path == "/api/shot_compare":
            # two players' shooting; a season each, or "career" (since 1996-97)
            qs = parse_qs(url.query)
            arg = lambda k: (qs.get(k) or [""])[0]
            from engine import roster, shots
            version = MEMO.version          # changes when a new database arrives
            by_id = {p["id"]: p for p in roster.get_players()}
            try:
                sides = []
                for k in ("a", "b"):
                    pid = int(arg(k))
                    season = arg(k + "s")
                    season = None if season in ("", "career") else season
                    if pid not in by_id:
                        raise ValueError("Unknown player.")
                    if season and season < shots.FIRST_SHOT_SEASON:
                        raise ValueError(f"Shot charts start in {shots.FIRST_SHOT_SEASON}.")
                    sides.append((by_id[pid], season))
                with _db() as conn:
                    body = shots.compare(conn, *sides)
                    conn.commit()
            except shots.NoShots as e:
                what, have = e.args if len(e.args) == 2 else ("that season", [])
                return self._json(404, {"error": f"There's no shot chart for {what} yet."
                                                 + (f" The seasons we have: {', '.join(have)}." if have else "")})
            except ValueError as e:
                return self._json(400, {"error": str(e)})
            except Exception:
                traceback.print_exc()
                return self._json(500, {"error": "Couldn't compare those two."})
            if dbsync.URL and version == MEMO.version:      # without a URL, charts can still be fetched during the day
                while len(COMPARED) >= COMPARED_MAX:
                    COMPARED.pop(next(iter(COMPARED)), None)
                COMPARED[pair] = body
            return self._json(200, body)

        if url.path == "/api/primes":
            # every star's seasons in pieces; the page weighs and ranks them
            hit = _LEADERS_CACHE.get("primes")
            if hit and (hit[0] == FOREVER or time.time() - hit[0] < 3600):
                return self._json(200, hit[1], keep="primes")
            from engine import primes
            with _db() as conn:
                body = primes.payload(conn)
            if body is None:
                return self._json(404, {"error": "Primes aren't built yet: run seed.py --advanced bballref.zip."})
            _LEADERS_CACHE["primes"] = (time.time(), body)
            return self._json(200, body, keep="primes")

        if url.path == "/api/box":
            from engine import box
            with _db() as conn:
                body = box.game(conn, (parse_qs(url.query).get("id") or [""])[0].strip().removeprefix("game-"))
            return self._json(200, body) if body else self._json(404, {"error": "There's no box score for that game."})

        if url.path == "/api/results":
            from engine import box, live
            hit = _LEADERS_CACHE.get("results")
            if not hit or time.time() - hit[0] > 60:
                with _db() as conn:
                    hit = _LEADERS_CACHE["results"] = (time.time(), box.recent(conn, live.scores()))
            return self._json(200, hit[1])

        if url.path == "/api/pages":
            return self._json(200, _page_index(), keep="pages")

        if url.path == "/api/leaders/catalog":
            from engine import leaders
            return self._json(200, leaders.catalog())

        if url.path == "/api/leaders":
            qs = parse_qs(url.query)
            arg = lambda k, d: (qs.get(k) or [d])[0]
            key = (arg("stat", "pts"), arg("who", "players"), arg("scope", "season"), arg("per", "game"))
            hit = _LEADERS_CACHE.get(key)
            if hit and time.time() - hit[0] < 600:
                return self._json(200, hit[1])
            try:
                from engine import leaders
                with _db() as conn:
                    body = leaders.board(conn, *key)
            except ValueError as e:
                return self._json(400, {"error": str(e)})
            except Exception:
                traceback.print_exc()
                return self._json(500, {"error": "Could not build that leaderboard."})
            _LEADERS_CACHE[key] = (time.time(), body)
            return self._json(200, body)

        if url.path == "/api/live":
            from engine import live
            games = live.scores()
            return self._json(200, {"games": games, "pending": _pending(games)})

        if url.path == "/api/catchup":
            return self._json(200, _catch_up())

        if url.path == "/api/preview":
            gid = (parse_qs(url.query).get("id") or [""])[0].removeprefix("game-")
            try:
                from engine import preview, schedule
                with _db() as conn:
                    games = schedule.load(conn)
                    row = games[games["game_id"].astype(str) == gid]
                    if row.empty:
                        return self._json(404, {"error": "No such game."})
                    return self._json(200, preview.build(conn, row.iloc[0]))
            except Exception:
                traceback.print_exc()
                return self._json(500, {"error": "Could not build that preview."})

        if url.path == "/api/previews":
            try:
                self._json(200, _soon(SNAPSHOTS["previews"].get(wait=30)))
            except Exception:
                traceback.print_exc()
                self._json(500, {"error": "Could not build game previews."})
            return

        if url.path == "/api/projections":
            try:
                self._json(200, _get_projections())
            except Exception:
                traceback.print_exc()
                self._json(500, {"error": "Could not compute projections."})
            return

        if url.path == "/api/popular":
            conn = _site_db()
            try:
                return self._json(200, {"questions": popular.popular(conn)})
            finally:
                conn.close()

        if url.path == "/api/findings":
            try:
                self._json(200, _get_findings())
            except Exception:
                traceback.print_exc()
                self._json(500, {"error": "Could not compute findings."})
            return

        if url.path != "/api/ask":
            return super().do_GET()

        question = (parse_qs(url.query).get("q") or [""])[0].strip()
        if not question:
            return self._json(400, {"error": "Ask a question with ?q=..."})
        visitor = client_ip(self)
        wait = LIMITS.check("ask", visitor)
        if wait:
            when = f"{wait} seconds" if wait < 120 else f"{round(wait / 60)} minutes"
            return self._json(429, {"error": f"That's a lot of questions at once. Try again in {when}."},
                              headers={"Retry-After": str(wait)})
        try:
            body = answer(question[:300], visitor)
            self._json(200, body)
            if body.get("category") != "unknown" and not body.get("declined") and body.get("rows"):
                conn = _site_db()
                try:
                    popular.record(conn, question, visitor)
                finally:
                    conn.close()
        except Exception:
            traceback.print_exc()
            self._json(500, {"error": "Something went wrong answering that."})

    # ---- the desk

    def _desk_page(self):
        if not desk_store.password():
            return self.send_error(404)
        data = (WEB_DIR / "desk.html").read_bytes()
        self._replied = True
        self.send_response(200)
        for name, value in (("Content-Type", "text/html; charset=utf-8"), ("Content-Length", str(len(data))), ("X-Robots-Tag", "noindex"), ("X-Frame-Options", "DENY"), ("Referrer-Policy", "same-origin")):
            self.send_header(name, value)
        if urlparse(self.path).path != "/desk.html":      # end_headers adds it for .html
            self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _desk_token(self):
        for part in (self.headers.get("Cookie") or "").split(";"):
            name, _, value = part.strip().partition("=")
            if name == DESK_COOKIE:
                return value
        return ""

    def _desk_cookie(self, token, age):
        local = (self.headers.get("Host") or "").split(":")[0] in ("localhost", "127.0.0.1")
        return {"Set-Cookie": f"{DESK_COOKIE}={token}; Path=/; Max-Age={age}; HttpOnly; SameSite=Strict" + ("" if local else "; Secure")}

    def _desk(self, what, qs=None, given=None):
        """Reads (given is None) and saves. Everything but signing in needs a session."""
        private = {"Cache-Control": "no-store"}
        if not desk_store.password():
            return self._json(404, {"error": "There's no desk here."})
        if given is not None and what == "login":
            who = client_ip(self)
            wait = DESK_LOGINS.check("desk", who) or DESK_LOGINS.check("desk_all", "all")
            if wait:
                return self._json(429, {"error": f"Too many tries. Wait {max(round(wait / 60), 1)} minutes."}, headers={"Retry-After": str(wait)})
            token = desk_store.sign_in(str(given.get("password") or ""))
            if not token:
                return self._json(401, {"error": "That isn't the password."})
            return self._json(200, {"ok": True}, headers=self._desk_cookie(token, desk_store.SESSION_DAYS * 86400))
        if given is not None and what == "logout":
            return self._json(200, {"ok": True}, headers=self._desk_cookie("", 0))
        if not desk_store.signed_in(self._desk_token()):
            return self._json(401, {"error": "Sign in first."}, headers=private)
        if not dbsync.ready.is_set():
            return self._json(503, {"error": "Courtside is loading its stats. Try again in a few seconds."}, headers={"Retry-After": "3"})
        try:
            body = desk_read(what, qs) if given is None else desk_save(what, given)
        except desk_store.DeskError as e:
            return self._json(400, {"error": str(e)}, headers=private)
        return self._json(200, body, headers=private) if body is not None else self._json(404, {"error": "There's nothing there."})

    def do_POST(self):
        """Only the desk takes any. A page elsewhere can't send JSON here with the
        editor's cookie: it's SameSite, and another origin is turned away."""
        self._replied = False
        try:
            path = urlparse(self.path).path
            origin = self.headers.get("Origin")
            internal = path.startswith("/api/internal/") and self._from_desk()
            if not path.startswith("/api/desk/") and not internal:
                return self._json(404, {"error": "There's nothing there."})
            if origin and urlparse(origin).netloc != self.headers.get("Host"):
                return self._json(403, {"error": "That came from another site."})
            if (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
                return self._json(415, {"error": "Send JSON."})
            try:
                size = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                size = -1
            if not 0 < size <= DESK_MAX:
                return self._json(413, {"error": "That's too much to save at once."})
            try:
                given = json.loads(self.rfile.read(size))
            except ValueError:
                given = None
            if not isinstance(given, dict):
                return self._json(400, {"error": "That couldn't be read."})
            if internal:
                if not dbsync.ready.is_set():
                    return self._json(503, {"error": "Courtside is loading its stats. Try again in a few seconds."}, headers={"Retry-After": "3"})
                body = desk_ask(path.removeprefix("/api/internal/"), given)
                return self._json(200, body, headers={"Cache-Control": "no-store"}) if body else self._json(404, {"error": "There's nothing there."})
            self._desk(path.removeprefix("/api/desk/"), given=given)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            traceback.print_exc()
            if not self._replied:
                self._json(500, {"error": "Something went wrong saving that."})

    def _from_desk(self):
        key = (os.environ.get("DESK_API_KEY") or "").strip()
        given = self.headers.get("Authorization") or ""
        return len(key) >= 20 and hmac.compare_digest(given.encode(), f"Bearer {key}".encode())

    def _page(self):
        """The search page, gzipped once per change: not every host compresses it.
        A browser that already has this version is told so, and downloads nothing."""
        file = WEB_DIR / "index.html"
        site = editorial.published().get("site")        # its words, look and order, when the desk has changed them
        at = (file.stat().st_mtime_ns, json.dumps(site))
        page = dict(_PAGE)
        if page.get("at") != at:
            body = file.read_bytes()
            try:
                body = editorial.page(body.decode(), site).encode()
            except Exception:                           # the page always loads, with its own words at worst
                traceback.print_exc()
            page = {"at": at, "body": body, "gzip": gzip.compress(body, 9), "tag": f'W/"{hashlib.sha256(body).hexdigest()[:16]}"'}
            _PAGE.update(page)
        self._replied = True
        have = [t.strip().removeprefix("W/") for t in (self.headers.get("If-None-Match") or "").split(",")]
        same = page["tag"].removeprefix("W/") in have
        self.send_response(304 if same else 200)
        self.send_header("ETag", page["tag"])
        self.send_header("Vary", "Accept-Encoding")
        if same:
            return self.end_headers()
        data = page["body"]
        if "gzip" in (self.headers.get("Accept-Encoding") or ""):
            data = page["gzip"]
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _json(self, status, body, headers=None, keep=None):
        """keep: a name for a big body that's the same for everyone, to hold on to it compressed."""
        zipped = "gzip" in (self.headers.get("Accept-Encoding") or "")
        kept = _PACKED.get(keep) if keep and zipped else None
        if kept and kept[0] is body:
            data = kept[1]
        else:
            data = json.dumps(body, ensure_ascii=False, default=str, separators=(",", ":")).encode()
            zipped = zipped and len(data) > 1_400           # below that it's one packet either way
            if zipped:
                data = gzip.compress(data, compresslevel=6)
                if keep:
                    _PACKED[keep] = (body, data)
        self._replied = True
        self.send_response(status)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        if zipped:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):
        if "/api/ask" in self.path:
            sys.stderr.write(f"{unquote_q(self.path)}\n")


def unquote_q(path):
    q = parse_qs(urlparse(path).query).get("q", [""])[0]
    return f"  asked: {q}"


def main():
    port = 8000
    if "--port" in sys.argv:
        port = int(sys.argv[sys.argv.index("--port") + 1])
    # 127.0.0.1 by default; Docker passes --host 0.0.0.0 so the mapped port reaches it
    host = sys.argv[sys.argv.index("--host") + 1] if "--host" in sys.argv else "127.0.0.1"
    server = ThreadingHTTPServer((host, port), Handler)
    desk_store.STORE.get()              # read what the editor saved before the first visitor asks
    editorial.READER.get()
    if dbsync.URL:
        from engine import handlers
        dbsync.start(handlers.DB_PATH, _new_database, _new_home)
    if "--no-warm" not in sys.argv:
        start_warmer([SNAPSHOTS["games"], SNAPSHOTS["findings"], SNAPSHOTS["signals"],
                      SNAPSHOTS["projections"], SNAPSHOTS["previews"]], after=dbsync.ready)
    print(f"courtside-signals running at http://localhost:{port}  (Ctrl-C to stop)")
    if desk_store.password():
        print(f"Desk: http://localhost:{port}/desk" + ("" if desk_store.permanent() else "  (saves will be lost when this host restarts: set COURTSIDE_DESK_REPO and COURTSIDE_DESK_TOKEN)"))
    print(f"LLM fallback: {MODEL}" if USE_LLM else
          "LLM fallback: off (set ANTHROPIC_API_KEY, or COURTSIDE_MODEL=ollama/<name>)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
