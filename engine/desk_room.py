"""What the desk (/desk) shows the editor: what moved each team, the games coming up,
questions worth recommending, and posts from Reddit and X turned into questions.

Reads only what the daily job already worked out (engine/power.py `explain`), so
opening the desk costs a small server little.
"""

import html
import json
import re
import secrets
import sqlite3
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

from engine import desk as D, playoff_model as M, power_words as W
from engine.desk_store import STORE, DeskError
from engine.vocab import CURRENT_SEASON, TEAMS

BIG = 0.25              # points of strength: a smaller change in a cause isn't worth listing
CLOSE = 3               # places apart for a game to count as one that can swap two teams
PER_KIND = 4            # suggestions from one source


def _stored(conn, sql, params=()):
    try:
        row = conn.execute(sql, params).fetchone()
        return json.loads(row[0]) if row else None
    except sqlite3.Error:
        return None


def weeks(conn):
    """{monday: ranking} for the current model, oldest first."""
    try:
        rows = conn.execute("SELECT monday, body FROM power_weeks WHERE version = ? ORDER BY monday", (M.VERSION,)).fetchall()
    except sqlite3.Error:
        return {}
    return {m: b for m, b in ((m, json.loads(b)) for m, b in rows) if b.get("teams")}


# ---------------------------------------------------------------- what moved each team

def why(before, after):
    """[{cause, points}] biggest first: how much of a team's change each cause explains."""
    a, b = before.get("causes") or {}, after.get("causes") or {}
    if not a or not b:
        return []
    change = {k: round(b.get(k, 0) - a.get(k, 0), 1) for k in W.CAUSES}
    return [{"cause": W.CAUSES[k], "points": v} for k, v in sorted(change.items(), key=lambda x: -abs(x[1])) if abs(v) >= BIG]


def _results(conn, start, end):
    """{team: [{opp, home, won, margin}]} for games from start up to (not on) end."""
    out = {}
    for team, matchup, wl, margin in conn.execute("SELECT team, matchup, wl, plus_minus FROM team_games WHERE season = ? AND wl IS NOT NULL AND date(game_date) >= ? AND date(game_date) < ? "
                                                  "ORDER BY game_date", (CURRENT_SEASON, start, end)):
        out.setdefault(team, []).append({"opp": matchup[-3:], "home": "@" not in matchup, "won": wl == "W", "margin": int(margin or 0)})
    return out


def _step(conn, before, after, start, end):
    """Each team's move between two rankings, in the later one's order."""
    old = {t["team"]: t for t in (before or {}).get("teams", [])}
    played = _results(conn, start, end) if start else {}
    out = []
    for t in after["teams"]:
        o = old.get(t["team"])
        out.append({"team": t["team"], "name": t["name"], "rank": t["rank"], "tier": t["tier"], "strength": t["strength"], "record": t["record"], "reason": t.get("reason"),
                    "was": o["rank"] if o else None, "change": round(t["strength"] - o["strength"], 1) if o else None,
                    "why": why(o, t) if o else [], "games": played.get(t["team"], [])})
    return out


def rankings(conn):
    """The latest ranking and what moved it, where it's heading, and the editor's changes."""
    kept = weeks(conn)
    if not kept:
        return None
    days = list(kept)
    latest, before = days[-1], days[-2] if len(days) > 1 else None
    now = _stored(conn, "SELECT body FROM site_snapshots WHERE name = 'power_now'")
    ahead = None
    if now and now["through"] >= latest:       # games since the latest Monday are in it
        end = (pd.Timestamp(now["through"]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        ahead = {"through": now["through"], "teams": _step(conn, kept[latest], now, latest, end)}
    saved = (STORE.get().get("rankings") or {}).get(latest) or {}
    return {"monday": latest, "before": before, "tiers": kept[latest].get("tiers"), "teams": _step(conn, kept.get(before), kept[latest], before, latest),
            "ahead": ahead, "explained": bool(kept[latest]["teams"][0].get("causes")),
            "draft": saved.get("draft") or {"intro": "", "notes": {}}, "live": saved.get("live"), "at": saved.get("at")}


# ---------------------------------------------------------------- the games coming up

def _ranks(conn):
    now = _stored(conn, "SELECT body FROM site_snapshots WHERE name = 'power_now'")
    kept = weeks(conn)
    body = now or (kept[max(kept)] if kept else None)
    return {t["team"]: t for t in body["teams"]} if body else {}


def matchups(conn, start=None, days=7):
    """Every game in the `days` days from start, with what it could do to the ranking. Best first within a day is
    left to the page; `interest` is how much it matters: good teams, close to each other."""
    start = start or D.now().date().isoformat()
    end = (pd.Timestamp(start) + pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    try:
        rows = conn.execute("SELECT game_id, date_est, start_utc, home, home_name, away, away_name FROM schedule WHERE status < 3 AND date_est >= ? AND date_est < ? ORDER BY start_utc", (start, end)).fetchall()
    except sqlite3.Error:
        return []
    from engine import recap
    ranks, out = _ranks(conn), []
    for gid, day, at, home, home_name, away, away_name in rows:
        h, a = ranks.get(home), ranks.get(away)
        g = {"id": str(gid), "day": day, "start": at, "home": {"team": home, "name": home_name}, "away": {"team": away, "name": away_name}, "stakes": [], "interest": 0.0}
        if h and a:
            for side, t in (("home", h), ("away", a)):
                g[side].update(rank=t["rank"], strength=t["strength"], record=t["record"])
            hi, lo = sorted((h, a), key=lambda t: t["rank"])
            apart = lo["rank"] - hi["rank"]
            g["interest"] = round(h["strength"] + a["strength"] - 100 - 1.2 * (hi["strength"] - lo["strength"]), 1)
            if lo["rank"] <= 5:
                g["stakes"].append("Two of the top five")
            elif lo["rank"] <= 10:
                g["stakes"].append("Two of the top ten")
            if apart <= CLOSE:
                g["stakes"].append(f"{apart} {'place' if apart == 1 else 'places'} apart, {hi['strength'] - lo['strength']:.1f} in strength: could swap them")
            elif hi["rank"] <= 5 and lo["rank"] > 20:
                g["stakes"].append("A loss would cost the favorite")
        if (h and a and max(h["rank"], a["rank"]) <= 16):
            past = recap.last_meeting(conn, away, home, CURRENT_SEASON)
            if past:
                g["stakes"].append(f"They met in last season's {past['round']}")
                g["interest"] += 3
        out.append(g)
    return out


# ---------------------------------------------------------------- questions worth recommending

def _span(week):
    """(first day, number of days) still to come in a week."""
    today = D.now().date().isoformat()
    first = max(week, today)
    return first, max((pd.Timestamp(week) + pd.Timedelta(days=7) - pd.Timestamp(first)).days, 1)


def suggestions(conn, week, context=None, signals=None, asked=(), limit=16, doc=None):
    """[{q, why, from}] the site can answer: from the ranking's biggest moves, the best
    games of the week, saved posts, today's headlines and what visitors ask. Ones already
    recommended in the last four weeks are left out."""
    from engine import next_questions as N
    from engine.parser import normalize
    from engine.upcoming import ordinal
    doc, pool = STORE.get() if doc is None else doc, []
    r = rankings(conn)
    if r and context:
        week_moves = sorted((t for t in r["teams"] if t["was"]), key=lambda t: -abs(t["change"] or 0))
        for t in week_moves[:PER_KIND]:
            up, places = t["change"] > 0, abs(t["was"] - t["rank"])
            wanted = ("power_rankings", "team_form", "season_wins", "team_stat") if up else ("team_profile", "without", "season_wins", "team_split")
            options = [x for x in N.for_team(t["team"], context) if x[2] in wanted]
            q = N.pick(options, n=1)
            if q:
                cause = f", mostly {t['why'][0]['cause'].lower()}" if t["why"] else ""
                moved_by = f"{'Up' if t['rank'] < t['was'] else 'Down'} {places} to {ordinal(t['rank'])}" if places else f"Still {ordinal(t['rank'])}, but {'gained' if up else 'lost'} {abs(t['change'])} in strength"
                pool.append({"q": q[0], "why": f"{moved_by}{cause}", "from": "Rankings", "score": 8 + abs(t["change"] or 0)})
    first, days = _span(week)
    for g in sorted(matchups(conn, first, days), key=lambda g: -g["interest"])[:PER_KIND]:
        day = pd.Timestamp(g["day"]).strftime("%A")
        q = f"{N.nick(g['away']['team'])} vs {N.nick(g['home']['team'])} key stats"
        pool.append({"q": q, "why": f"They play {day}" + (f". {g['stakes'][0]}" if g["stakes"] else ""), "from": "Games", "score": 8 + g["interest"] / 10})
    for p in (doc.get("posts") or [])[:12]:
        for q in p["questions"][:2]:
            pool.append({"q": q, "why": f"From a post{' on ' + p['site'] if p.get('site') else ''}: {_short(p['text'], 90)}", "from": "Posts", "score": 9})
    for s in (signals or [])[:12]:
        pool.append({"q": s["question"], "why": s.get("short_title") or s.get("source_title") or "", "from": "Headlines", "score": 7 + min(s.get("mentions", 1), 3) / 2})
    for q in asked[:6]:
        pool.append({"q": q, "why": "Visitors ask this", "from": "Visitors", "score": 6})
    recent = sorted(k for k in doc.get("questions") or {} if k < week)[-4:]
    skip = {normalize(x["q"]) for k in recent for x in doc["questions"][k].get("live") or []}
    out, count = [], {}
    for x in sorted(pool, key=lambda x: -x["score"]):
        key = normalize(x["q"])
        if key in skip or count.get(x["from"], 0) >= PER_KIND or not answerable(x["q"]):
            continue
        skip.add(key)
        count[x["from"]] = count.get(x["from"], 0) + 1
        out.append({k: x[k] for k in ("q", "why", "from")})
    return out[:limit]


def answerable(question):
    """Whether the rules read the whole question, so every reader gets the same answer."""
    from engine.parser import parse, unread_words
    category, _ = parse(question)
    return category not in ("unknown", "ambiguous") and not unread_words(question, category)


# ---------------------------------------------------------------- posts from Reddit and X

REDDIT = re.compile(r"https?://(?:www\.|old\.|new\.|m\.)?reddit\.com/r/(\w+)/comments/(\w+)(?:/[^\s/?#]*)?(?:/(\w+))?", re.I)
SHORT_REDDIT = re.compile(r"https?://redd\.it/(\w+)", re.I)
X = re.compile(r"https?://(?:www\.|mobile\.)?(?:twitter|x)\.com/(\w{1,15})/status/(\d+)", re.I)
MAX_POSTS = 200


def _get(url, opener=urllib.request.urlopen):
    req = urllib.request.Request(url, headers={"User-Agent": "courtside-signals/0.1 (desk)", "Accept": "application/json"})
    with opener(req, timeout=8) as r:
        return json.loads(r.read(2_000_000))


def _short(text, n):
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "…"


def _plain(markup):
    return html.unescape(re.sub(r"<[^>]+>", "", re.sub(r"<br\s*/?>", "\n", markup or ""))).strip()


def find(line):
    """(site, address, author) of the post a line links to, rebuilt from its parts so that
    nothing but Reddit and X is ever requested. None when it isn't one."""
    m = X.search(line)
    if m:
        return "X", f"https://x.com/{m[1]}/status/{m[2]}", f"@{m[1]}"
    m = REDDIT.search(line)
    if m:
        return "Reddit", f"https://www.reddit.com/r/{m[1]}/comments/{m[2]}/" + (f"_/{m[3]}/" if m[3] else ""), f"r/{m[1]}"
    m = SHORT_REDDIT.search(line)
    return ("Reddit", f"https://www.reddit.com/comments/{m[1]}/", "Reddit") if m else None


def read_post(site, address, opener=urllib.request.urlopen):
    """{title, text, author} from the site itself. Raises OSError or ValueError when it won't say."""
    if site == "X":
        got = _get("https://publish.x.com/oembed?" + urllib.parse.urlencode({"url": address, "omit_script": "1", "dnt": "true"}), opener)
        said = re.search(r"<p[^>]*>(.*?)</p>", got.get("html") or "", re.S)
        text = re.sub(r"\s*(pic\.twitter\.com|https://t\.co)/\w+", "", _plain(said[1])) if said else ""
        if not text:
            raise ValueError("no text in that post")
        return {"title": text, "text": text, "author": got.get("author_name")}
    got = _get(address.rstrip("/") + ".json?raw_json=1&limit=1", opener)
    post = got[0]["data"]["children"][0]["data"]
    comment = "/_/" in address and got[1]["data"]["children"]
    if comment:
        c = comment[0]["data"]
        return {"title": post["title"], "text": c.get("body") or post["title"], "author": f"u/{c.get('author')} in r/{post['subreddit']}", "score": c.get("score")}
    return {"title": post["title"], "text": "\n".join(x for x in (post["title"], post.get("selftext")) if x), "author": f"r/{post['subreddit']}", "score": post.get("score")}


def questions_from(title, text, context=None):
    """(questions, teams, players): what a post makes you want to ask, in questions the site
    can answer. The post's own question first, if it has one we can read."""
    from engine import headlines as H, next_questions as N
    from engine.discourse import _theme_questions
    frame = H.frame_for({"title": title, "body": text if text != title else "", "url": ""})
    qs = [s.strip() for s in re.findall(r"[^.!?\n]{8,120}\?", text) if not re.search(r"\b(he|him|his|they|them|their|it|this|that|these|those|we|you|i)\b", s, re.I)]
    qs += [q for q, _ in H.questions(frame)] + [q for q, _ in _theme_questions(text)]
    players, teams = [p for p in frame.get("players") or [] if p], [t for t in frame.get("teams") or [] if t in TEAMS]
    if context:
        more = [x for p in players[:2] for x in N.for_player(p, context)] + [x for t in teams[:2] for x in N.for_team(t, context)]
        qs += N.pick(more, n=4)
    out = []
    for q in qs:
        if len(q) <= D.LIMITS["question"] and q.lower() not in {o.lower() for o in out} and answerable(q):
            out.append(q)
    return out[:5], teams, players


def add_posts(given, context=None, opener=urllib.request.urlopen):
    """Save what was pasted: links, one a line, or the text of a single post (with its
    link, if there is one). Returns {added, unread}: `unread` are links whose site wouldn't show them."""
    given = str(given or "").strip()
    if not given:
        raise DeskError("Paste a link or the text of a post.")
    if len(given) > 8000:
        raise DeskError("That's too long for one go. Paste fewer posts at a time.")
    lines = [l.strip() for l in given.splitlines() if l.strip()]
    only_links = all(re.fullmatch(r"https?://\S+", l) for l in lines)
    new, unread = [], []
    if only_links:
        have = {p.get("url") for p in STORE.get().get("posts") or []}
        for line in dict.fromkeys(lines[:10]):
            where = find(line)
            if not where:
                unread.append({"url": line, "why": "Only links to a Reddit or X post work here. For a Reddit share link (/s/…), open it and copy the full address."})
                continue
            site, address, author = where
            if address in have:
                unread.append({"url": address, "why": "It's already here."})
                continue
            try:
                p = read_post(site, address, opener)
            except (OSError, ValueError, KeyError, IndexError, TypeError):
                unread.append({"url": address, "why": f"{site} didn't let the server read it. Paste the post's text with the link on its own line."})
                continue
            new.append({"url": address, "site": site, "author": p.get("author") or author, "score": p.get("score"), "title": p["title"], "text": p["text"][:2000]})
    else:
        where = next((w for w in map(find, lines) if w), None)
        text = "\n".join(l for l in lines if not re.fullmatch(r"https?://\S+", l))
        new.append({"url": where[1] if where else None, "site": where[0] if where else None, "author": where[2] if where else None, "score": None,
                    "title": _short(text.split("\n")[0], 300), "text": text[:2000]})
    for p in new:
        qs, teams, players = questions_from(p.pop("title"), p["text"], context)
        p.update(id=secrets.token_hex(4), questions=qs, teams=teams, players=players, at=D.now().isoformat(timespec="minutes"))
    if new:
        STORE.change(lambda doc: doc.update(posts=(new + (doc.get("posts") or []))[:MAX_POSTS]), f"Add {len(new)} post{'s' if len(new) > 1 else ''}")
    return {"added": new, "unread": unread}
