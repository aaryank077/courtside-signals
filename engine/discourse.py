"""Reddit / news discourse scraper.

Reads fan discourse — Reddit r/nba (when credentials are set) or NBA news
from ESPN, The Athletic, CBS Sports and Yahoo Sports (public feeds, no auth;
see FEEDS) — and turns each post into stat questions
the query engine can answer. Headlines go through engine/headlines.py (a
typed frame per story, questions by story kind, and a parse check); Reddit
discussion themes ("medical advances / longevity") still map through
_THEMES.

Reddit setup (optional, richer signal):
    Set REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET environment variables,
    then `pip install praw`.  Create a free "script" app at
    https://www.reddit.com/prefs/apps to get the credentials.

News (default):
    Works without any setup. ESPN's public news API plus the outlets' RSS
    feeds, stories from about the last day and a half. Bleacher Report has no
    public feed and blocks automated requests, so it isn't included.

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


# Outlets with public RSS feeds (headline, a sentence or two, link). Bleacher
# Report blocks automated requests and has no public feed, so it isn't here.
FEEDS = {
    "The Athletic": "https://www.nytimes.com/athletic/rss/nba/",
    "CBS Sports": "https://www.cbssports.com/rss/headlines/nba/",
    "Yahoo Sports": "https://sports.yahoo.com/nba/rss/",
}
FEED_MAX_AGE_H = 36   # only stories from about the last day and a half
FEED_PER_OUTLET = 15


def _rss_posts(outlet, url, max_age_h=FEED_MAX_AGE_H, limit=FEED_PER_OUTLET):
    """Recent items from one outlet's RSS feed as posts."""
    import html
    import xml.etree.ElementTree as ET
    from datetime import datetime, timedelta, timezone
    from email.utils import parsedate_to_datetime

    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=10) as r:
        root = ET.fromstring(r.read())
    cutoff = datetime.now(timezone.utc) - timedelta(hours=max_age_h)
    strip = lambda t: re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(t or ""))).strip()
    posts = []
    for item in root.iter("item"):
        title = strip(item.findtext("title"))
        if not title:
            continue
        try:
            when = parsedate_to_datetime(item.findtext("pubDate") or "")
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            if when < cutoff:
                continue
        except (TypeError, ValueError):
            pass
        posts.append({"title": title, "body": strip(item.findtext("description"))[:600],
                      "url": (item.findtext("link") or "").strip(), "score": 0, "outlet": outlet})
        if len(posts) >= limit:
            break
    return posts


def _news_posts(limit):
    """ESPN plus every RSS outlet; one outlet failing doesn't stop the rest."""
    posts = []
    try:
        posts += [{**p, "outlet": "ESPN"} for p in _espn_posts(limit)]
    except Exception:
        pass
    for outlet, url in FEEDS.items():
        try:
            posts += _rss_posts(outlet, url)
        except Exception:
            continue
    return posts


def _fetch_posts(sort, limit):
    """r/nba when Reddit credentials are set; otherwise the news outlets."""
    try:
        return [{**p, "outlet": "r/nba"} for p in _reddit_posts(sort, limit)], "reddit"
    except Exception:
        return _news_posts(limit), "news"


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


MAX_HEADLINE = 70


def short_headline(title):
    """A card-sized headline: no "Sources:" prefix, no quote or aside after a
    colon or dash, no final score, no filler; about 70 characters at most,
    cut at a clause break. The full title stays as the link's tooltip."""
    t = re.sub(r"^\s*(sources?|report|breaking|reports?)\s*:\s*", "", title.strip(), flags=re.I)
    t = re.sub(r"\s+[-|]\s+(ESPN|Yahoo Sports|CBS Sports|The Athletic)\s*$", "", t)
    # an aside or quote after a colon / dash, if what's before stands on its own
    for sep in (" — ", " – ", ": ", "; "):
        head = t.split(sep)[0]
        if sep in t and len(head) >= 24:
            t = head
            break
    t = re.sub(r"\s+but\s+['‘’\"].*$", "", t)                  # "... but 'feels great'"
    t = re.sub(r"\s*\([^)]*\)", "", t)                          # parentheticals
    t = re.sub(r"\s+\d{2,3}-\d{2,3}\b", "", t)                    # final scores
    t = re.sub(r"\b(the|reportedly)\s+", "", t, flags=re.I) if len(t) > MAX_HEADLINE else t
    t = re.sub(r"\s{2,}", " ", t).strip(" ,")
    if len(t) <= MAX_HEADLINE:
        return t
    # cut at the last clause break before the limit, else at a word
    cut = max(t.rfind(b, 0, MAX_HEADLINE + len(b)) for b in (" as ", " to ", ", ", " with ", " after ", " for "))
    if cut >= 30:
        return t[:cut].rstrip(" ,")
    return t[:MAX_HEADLINE].rsplit(" ", 1)[0].rstrip(" ,") + "…"


def _trade_headline(deal):
    """'Nuggets trade Gordon, Nnaji to Clippers for Hachimura, Jones Jr., Dunn'
    (two teams), or 'Three-team trade: Reaves to Kings, Murray to Lakers, ...'."""
    from engine.vocab import TEAMS
    word = lambda t: (TEAMS.get(t) or [t])[0].title() if not (TEAMS.get(t) or [""])[0][:1].isdigit() else TEAMS[t][0]
    last = lambda n: " ".join(n.split()[1:]) or n
    if len(deal["teams"]) == 2:
        a, b = deal["teams"]
        out = [last(m["player"]) for m in deal["moves"] if m["to"] == b]
        back = [last(m["player"]) for m in deal["moves"] if m["to"] == a]
        if out and back:
            return f"{word(a)} trade {', '.join(out)} to {word(b)} for {', '.join(back)}"
    n = {3: "Three", 4: "Four", 5: "Five"}.get(len(deal["teams"]), str(len(deal["teams"])))
    return f"{n}-team trade: " + ", ".join(f"{last(m['player'])} to {word(m['to'])}" for m in deal["moves"][:4])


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
    category, params = parse(question)
    names = [params.get("player")] + list(params.get("players") or [])
    names = [n for n in names if n]
    if not names:
        return True
    playing = {name.lower() for name in current.values()}
    # a current player against a legend ("Wemby vs Wilt at the same age") needs one
    check = any if category == "compare_at_age" else all
    return check(n.lower() in playing for n in names)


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
        source        str   "reddit" or "news"
        outlet        str   where the source post is from ("ESPN", "The Athletic", ...)
        outlets       list  every outlet whose stories raised this question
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
            # a trade report: store the deal, and ask to grade it
            deal = None
            if re.search(r"\btrad(e|es|ed|ing)\b", f"{post['title']} {post['body']}", re.I):
                from engine import trades as T
                # every report of the deal is merged into one (title and body both read)
                stored = None
                for text in (post["title"], post.get("body", "")):
                    deal = T.parse(text) if text else None
                    if deal:
                        try:
                            stored = T.store(conn, deal)
                        except sqlite3.Error:
                            stored = deal
                if stored and T.main_player(stored):
                    post["short"] = _trade_headline(stored)
                    candidates.append((f"Grade the {T.main_player(stored)} trade", "trade", "trade", post))
            if frame["main_player"]:
                continue   # a story about one player: league-wide themes would be off topic
            combined = " ".join(t for t in (post["title"], post["body"]) if t)
            for question, _ in _theme_questions(combined):
                cat, _ = parse(question)
                if cat != "unknown":
                    candidates.append((question, cat, "theme", post))

    # Pass 2: cluster by question, keep the highest-scoring source post
    clusters: dict = {}
    for question, cat, kind, post in candidates:
        if question not in clusters:
            clusters[question] = {"count": 0, "category": cat, "kind": kind, "best": post, "posts": []}
        clusters[question]["count"] += 1
        clusters[question]["posts"].append(post)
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
            "short_title": best.get("short") or short_headline(best["title"]),
            "source_url": best["url"],
            "score": best["score"],
            "mentions": cl["count"],
            "source": source,
            "outlet": best.get("outlet", "ESPN"),
            "outlets": sorted({p.get("outlet", "ESPN") for p in cl["posts"]}),
        })

    # questions with a story angle (how rare a line is, what a shot is worth)
    # before plain look-ups, then by how many posts raised them
    angle = {"without": -1, "expansion": 0, "big_game": 0, "shot_value": 0, "availability": 0, "usage": 0, "team_profile": 0,
             "compare_at_age": 0}
    # who it's about comes first: a story about Giannis leads one about Aaron
    # Gordon (engine/marquee.py's list), then the angle, then how many posts
    return sorted(signals, key=lambda s: (-profile(s), angle.get(s["category"], 1), -s["mentions"],
                                          -s["score"]))


def profile(signal):
    """How big the names in a headline are: 3 for a marquee player in the
    question, 2 for one in the headline, 1 for a marquee team, 0 otherwise;
    fantasy and betting roundups drop below everything."""
    from engine import marquee as M
    from engine.vocab import TEAMS
    q, title = signal.get("question", ""), signal.get("source_title", "")
    if signal.get("kind") == "fantasy" or re.search(r"\b(fantasy|bets?|betting|odds|picks|dfs|parlay|props?)\b", title.lower()):
        return -1
    if any(p in q for p in M.PLAYERS):
        return 3
    ascii_ = lambda t: t.encode("ascii", "ignore").decode().lower()
    t = ascii_(title)
    if any(ascii_(p) in t or ascii_(p.split()[-1]) in t.split() for p in M.PLAYERS):
        return 2
    words = {w for team in M.TEAMS for w in TEAMS.get(team, [])}
    if any(re.search(rf"\b{re.escape(w)}\b", t) for w in words):
        return 1
    return 0
