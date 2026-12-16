"""Local web app for courtside-signals. Uses only Python's standard library.

    venv/bin/python server.py            # then open http://localhost:8000
    venv/bin/python server.py --port 9000
    venv/bin/python server.py --no-llm   # rules only, never call a model

When ANTHROPIC_API_KEY is set (or COURTSIDE_MODEL names an ollama/ model),
questions the rules can't answer, or answered while skipping words, go to the
LLM text-to-SQL fallback (engine.llm_sql.ask_hybrid). Otherwise rules only.

Routes:
    GET /                  the search page (web/index.html)
    GET /api/ask?q=...     JSON: {question, category, source, answer, columns, rows,
                                  chart, sql, model, fallback}
"""

import json
import math
import re
import sys
import time
import traceback
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from engine.llm_sql import MODEL, ask_hybrid, llm_available, llm_usable
from engine.parser import ask

USE_LLM = "--no-llm" not in sys.argv and llm_available()

_signals_cache: dict = {"ts": 0.0, "data": []}
_SIGNALS_TTL = 900  # 15 minutes


_FINDINGS_TTL = 30 * 60
_findings_cache: dict = {"ts": 0.0, "data": []}


_projections: dict = {"day": None, "data": None, "building": False}


def _get_projections():
    """The Projections tab. Building takes about a minute, so it runs in a
    background thread; until it's done the page gets {"status": "building"}."""
    import threading
    from datetime import date
    today = date.today().isoformat()
    if _projections["data"] and _projections["day"] == today:
        return _projections["data"]
    if not _projections["building"]:
        _projections["building"] = True

        def run():
            import sqlite3
            from engine import handlers
            from engine import projections as P
            try:
                with sqlite3.connect(handlers.DB_PATH, timeout=60) as conn:
                    _projections.update(data=P.build(conn, progress=print), day=today)
            except Exception:
                traceback.print_exc()
            finally:
                _projections["building"] = False
        threading.Thread(target=run, daemon=True).start()
    return _projections["data"] or {"status": "building"}


def _get_findings():
    """Home-page findings, recomputed at most every 30 minutes."""
    if time.time() - _findings_cache["ts"] < _FINDINGS_TTL and _findings_cache["data"]:
        return _findings_cache["data"]
    import sqlite3
    from engine import handlers
    from engine.findings import findings
    with sqlite3.connect(handlers.DB_PATH) as conn:
        data = findings(conn)
    _findings_cache.update(ts=time.time(), data=data)
    return data


def _get_signals(sort="hot", limit=25):
    if time.time() - _signals_cache["ts"] < _SIGNALS_TTL:
        return _signals_cache["data"]
    from engine.discourse import fetch_signals
    data = fetch_signals(sort=sort, limit=limit)
    _signals_cache.update(ts=time.time(), data=data)
    return data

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


def rules_json(question, result):
    columns, rows = _table_json(result.get("table"))
    return {
        "question": question,
        "category": result["category"],
        "source": "rules",
        "params": result.get("params", {}),
        "answer": result["answer"],
        "columns": columns,
        "rows": rows,
        "chart": (result.get("data") or {}).get("chart"),
        "method": (result.get("data") or {}).get("method"),
        "fallback": result.get("fallback"),
        "players": answer_players(result) if result.get("category") != "unknown" else [],
    }


def answer_json(question):
    if not USE_LLM:
        return rules_json(question, ask(question))
    result = ask_hybrid(question)
    if result["source"] == "rules":
        return rules_json(question, result)
    if not llm_usable(result):
        # the LLM couldn't answer either: show the rules' reply and hints
        out = rules_json(question, result["rules"])
        out.update(source="rules", fallback=result["fallback"])
        return out
    base = {"question": question, "category": "llm", "source": "llm", "params": {}, "players": [],
            "chart": None, "method": None, "sql": result["sql"], "model": result["model"],
            "fallback": result["fallback"]}
    if result["status"] == "cannot_answer":
        return {**base, "answer": f"That isn't in this data: {result['reason']}",
                "columns": [], "rows": [], "declined": True}
    rows = [[_plain(v) for v in r] for r in result["rows"]]
    return {**base, "answer": llm_headline(result["columns"], rows),
            "columns": result["columns"], "rows": rows,
            "truncated": result.get("truncated", False)}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def do_GET(self):
        url = urlparse(self.path)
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

        if url.path == "/api/projections":
            try:
                self._json(200, _get_projections())
            except Exception:
                traceback.print_exc()
                self._json(500, {"error": "Could not compute projections."})
            return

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
        try:
            self._json(200, answer_json(question[:300]))
        except Exception:
            traceback.print_exc()
            self._json(500, {"error": "Something went wrong answering that."})

    def _json(self, status, body):
        data = json.dumps(body, ensure_ascii=False, default=str).encode()
        self.send_response(status)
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
    print(f"courtside-signals running at http://localhost:{port}  (Ctrl-C to stop)")
    print(f"LLM fallback: {MODEL}" if USE_LLM else
          "LLM fallback: off (set ANTHROPIC_API_KEY, or COURTSIDE_MODEL=ollama/<name>)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
