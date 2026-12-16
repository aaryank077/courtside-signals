"""Reddit/ESPN discourse scraper.

Reads fan discourse — Reddit r/nba (when credentials are set) or ESPN NBA
news (always available, no auth) — and turns each post into stat questions
the query engine can answer. Headlines go through engine/headlines.py (a
typed frame per story, questions by story kind, and a parse check); Reddit
discussion themes ("medical advances / longevity") still map through
_THEMES.

Reddit setup (optional, richer signal):
    Set REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET environment variables,
    then `pip install praw`.  Create a free "script" app at
    https://www.reddit.com/prefs/apps to get the credentials.

ESPN fallback:
    Works without any setup.  Uses site.api.espn.com (public, no key).

Public API
----------
fetch_signals(sort="hot", limit=25) -> list[dict]

Each item:
    question      str   a question parse() understands
    category      str   the parse() category it maps to
    kind          str   the story kind (big_game, game_winner, ...) or "theme"
    source_title  str   headline / thread title this came from
    source_url    str   link back to the source
    score         int   upvotes (Reddit) or 0 (ESPN)
"""

import json
import os
import re
import time
import urllib.request

from engine.parser import parse

_ESPN_URL = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/news?limit={limit}"
)
_REDDIT_BASE = "https://www.reddit.com"
_USER_AGENT = "courtside-signals/0.1 discourse-engine"

_STAT_LABEL = {
    "pts": "points", "reb": "rebounds", "ast": "assists",
    "stl": "steals", "blk": "blocks", "tov": "turnovers",
    "fg3m": "three-pointers", "fg3_pct": "three-point percentage",
    "fg_pct": "field goal percentage", "ftm": "free throws",
    "min": "minutes",
}


# ── Source fetchers ─────────────────────────────────────────────────────────

def _get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read().decode())


def _reddit_posts(sort, limit):
    """Fetch posts via PRAW.  Raises ImportError/KeyError if not configured."""
    import praw  # optional dep
    reddit = praw.Reddit(
        client_id=os.environ["REDDIT_CLIENT_ID"],
        client_secret=os.environ["REDDIT_CLIENT_SECRET"],
        user_agent=_USER_AGENT,
    )
    posts = []
    for p in reddit.subreddit("nba").search("", sort=sort, time_filter="day", limit=limit):
        posts.append({
            "title": p.title,
            "body": getattr(p, "selftext", "") or "",
            "url": _REDDIT_BASE + p.permalink,
            "score": p.score,
        })
    return posts


def _espn_posts(limit):
    data = _get_json(_ESPN_URL.format(limit=limit))
    posts = []
    for a in data.get("articles", []):
        headline = a.get("headline") or a.get("title") or ""
        desc = a.get("description") or ""
        url = a.get("links", {}).get("web", {}).get("href") or ""
        posts.append({"title": headline, "body": desc, "url": url, "score": 0})
    return posts


def _fetch_posts(sort, limit):
    """Try Reddit first; fall back to ESPN if credentials are missing."""
    try:
        return _reddit_posts(sort, limit), "reddit"
    except (ImportError, KeyError):
        return _espn_posts(limit), "espn"
    except Exception:
        return _espn_posts(limit), "espn"


# ── Discussion themes ───────────────────────────────────────────────────────

_THEMES = [
    {
        # "are superstars older now?", "stars are aging", etc.
        "patterns": [
            r"\b(age|aging|ageing|older|younger|how old)\b",
            r"\b(superstars?|stars|all.?nba|elite players?|top players?)\b",
        ],
        "require_all": True,
        "questions": [
            ("Are superstars older now than earlier?", "all_nba"),
            ("Oldest All-NBA players", "all_nba"),
        ],
    },
    {
        # "longevity", "medical advances", "playing into their 40s", etc.
        "patterns": [
            r"\b(longevity|long career|career length|playing longer|last longer"
            r"|modern medicine|medical (advances?|technology|science)"
            r"|injury prevention|load management|keeping players healthy)\b",
        ],
        "require_all": False,
        "questions": [
            ("Average career length of All-NBA players over time", "all_nba"),
        ],
    },
    {
        # GOAT debates
        "patterns": [
            r"\b(goat|greatest of all time|best ever|greatest ever|greatest player"
            r"|g\.o\.a\.t)\b",
        ],
        "require_all": False,
        "questions": [
            ("Who has the most career points?", "all_time"),
            ("Who has the most career assists?", "all_time"),
        ],
    },
    {
        # Three-point revolution / shooting evolution
        "patterns": [
            r"\b(three.?point (revolution|era|shooting|explosion)"
            r"|beyond the arc|shooting from deep|pace and space"
            r"|volume shooter|long.?range shooting)\b",
        ],
        "require_all": False,
        "questions": [
            ("Who leads the league in three-pointers?", "league_leaders"),
            ("Will anyone beat Curry's 3-point record?", "all_time"),
        ],
    },
    {
        # Scoring era / offense up
        "patterns": [
            r"\b(scoring (era|explosion|is up|has risen|increased)"
            r"|high.?scoring|more points|offense is better|offensive era)\b",
        ],
        "require_all": False,
        "questions": [
            ("Who leads the league in points?", "league_leaders"),
        ],
    },
    {
        # Load management / rest / durability — raises questions about career
        # length, not whether superstars are older.
        "patterns": [
            r"\b(load management|rest games?|durability"
            r"|playing through (pain|injury)|availability is a skill)\b",
        ],
        "require_all": False,
        "questions": [
            ("Average career length of All-NBA players over time", "all_nba"),
        ],
    },
]


def _theme_questions(text):
    """Return (question, category) pairs triggered by discourse themes."""
    out = []
    for theme in _THEMES:
        patterns = theme["patterns"]
        if theme["require_all"]:
            matched = all(_has(p, text) for p in patterns)
        else:
            matched = any(_has(p, text) for p in patterns)
        if matched:
            out.extend(theme["questions"])
    return out


def _has(pattern, text):
    return bool(re.search(pattern, text, re.I))


def _playing(question):
    """False for a question about a player with no game this season: a headline
    about a retired player (a court case, a coaching job) shouldn't become
    "<player> stats this season", which can only answer "no games"."""
    from engine import roster
    current = roster.current_season()
    if not current:
        return True          # this season's totals aren't loaded: can't tell
    _, params = parse(question)
    names = [params.get("player")] + list(params.get("players") or [])
    names = [n for n in names if n]
    if not names:
        return True
    playing = {name.lower() for name in current.values()}
    return all(n.lower() in playing for n in names)


# ── Main ────────────────────────────────────────────────────────────────────

def fetch_signals(sort="hot", limit=25):
    """Scrape r/nba (or ESPN) and return generated stat questions.

    Two-pass approach:
      Pass 1 — collect every (question, post) candidate across all posts.
      Pass 2 — cluster by question text, counting how many distinct posts
               triggered the same question.  The most-mentioned questions
               surface first; ties broken by post score.

    Each returned item:
        question      str   question the query engine can answer
        category      str   parse() category
        source_title  str   best-scoring post that triggered it
        source_url    str   link back to that post
        score         int   upvotes of the best-scoring source post
        mentions      int   how many posts generated this question
        source        str   "reddit" or "espn"
    """
    import sqlite3

    from engine import handlers, headlines

    posts, source = _fetch_posts(sort, limit)

    # Pass 1: gather all candidates (duplicates allowed across posts)
    candidates = []
    with sqlite3.connect(handlers.DB_PATH, timeout=10) as conn:
        for post in posts:
            frame = headlines.frame_for(post, conn)
            for question, cat in headlines.questions(frame):
                if _playing(question):
                    candidates.append((question, cat, frame["kind"], post))
            combined = " ".join(t for t in (post["title"], post["body"]) if t)
            for question, _ in _theme_questions(combined):
                cat, _ = parse(question)
                if cat != "unknown":
                    candidates.append((question, cat, "theme", post))

    # Pass 2: cluster by question, keep the highest-scoring source post
    clusters: dict = {}
    for question, cat, kind, post in candidates:
        if question not in clusters:
            clusters[question] = {"count": 0, "category": cat, "kind": kind, "best": post}
        clusters[question]["count"] += 1
        if post["score"] > clusters[question]["best"]["score"]:
            clusters[question]["best"] = post

    signals = []
    for question, cl in clusters.items():
        best = cl["best"]
        signals.append({
            "question": question,
            "category": cl["category"],
            "kind": cl["kind"],
            "source_title": best["title"],
            "source_url": best["url"],
            "score": best["score"],
            "mentions": cl["count"],
            "source": source,
        })

    # questions with a story angle (how rare a line is, what a shot is worth)
    # before plain look-ups, then by how many posts raised them
    angle = {"big_game": 0, "shot_value": 0}
    return sorted(signals, key=lambda s: (angle.get(s["category"], 1), -s["mentions"],
                                          -s["score"]))
