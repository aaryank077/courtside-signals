"""Head coaches: every coaching stint for the 30 franchises, matched to games.

Source: each franchise's "List of ... head coaches" page on Wikipedia (CC BY-SA
4.0), which lists every stint in order, interim coaches included, with
regular-season games, wins and losses. The NBA's own stats API only lists a
season's final head coach and none before the late 1990s, so it can't say who
coached a given game.

Matching stints to games: walk the franchise's regular-season games (from
team_games) in date order and give each stint its next run of games. A stint
is confirmed when the wins and losses in its run match the page exactly; if
they don't, nearby starting points are tried (pages sometimes count ABA or NBL
games the NBA's logs don't have). Stints that can't be confirmed fill the gaps
between confirmed ones, in order. The current coach gets everything after the
last earlier stint.
"""

import json
import re
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date

import pandas as pd

from engine.wikitables import tables

UA = {"User-Agent": "courtside-stats-app/0.1 (local NBA stats tool)"}
API = "https://en.wikipedia.org/w/api.php"
SEARCH = 200   # games either side of the expected start to look for an exact match

PAGES = {
    1610612737: ["List of Atlanta Hawks head coaches"],
    1610612738: ["List of Boston Celtics head coaches"],
    1610612739: ["List of Cleveland Cavaliers head coaches"],
    1610612740: ["List of New Orleans Pelicans head coaches"],
    1610612741: ["List of Chicago Bulls head coaches"],
    1610612742: ["List of Dallas Mavericks head coaches"],
    1610612743: ["List of Denver Nuggets head coaches"],
    1610612744: ["List of Golden State Warriors head coaches"],
    1610612745: ["List of Houston Rockets head coaches"],
    1610612746: ["List of Los Angeles Clippers head coaches"],
    1610612747: ["List of Los Angeles Lakers head coaches"],
    1610612748: ["List of Miami Heat head coaches"],
    1610612749: ["List of Milwaukee Bucks head coaches"],
    1610612750: ["List of Minnesota Timberwolves head coaches"],
    1610612751: ["List of Brooklyn Nets head coaches"],
    1610612752: ["List of New York Knicks head coaches"],
    1610612753: ["List of Orlando Magic head coaches"],
    1610612754: ["List of Indiana Pacers head coaches"],
    1610612755: ["List of Philadelphia 76ers head coaches"],
    1610612756: ["List of Phoenix Suns head coaches"],
    1610612757: ["List of Portland Trail Blazers head coaches"],
    1610612758: ["List of Sacramento Kings head coaches"],
    1610612759: ["List of San Antonio Spurs head coaches"],
    1610612760: ["List of Seattle SuperSonics head coaches", "List of Oklahoma City Thunder head coaches"],
    1610612761: ["List of Toronto Raptors head coaches"],
    1610612762: ["List of Utah Jazz head coaches"],
    1610612763: ["List of Memphis Grizzlies head coaches"],
    1610612764: ["List of Washington Wizards head coaches"],
    1610612765: ["List of Detroit Pistons head coaches"],
    1610612766: ["List of Charlotte Hornets head coaches"],
}

CREATE = [
    "CREATE TABLE IF NOT EXISTS wiki_pages (title TEXT PRIMARY KEY, fetched_on TEXT, revid INTEGER, html TEXT)",
]


# ------------------------------------------------------------------ fetching

def _commit(conn, tries=10):
    for attempt in range(tries):
        try:
            return conn.commit()
        except sqlite3.OperationalError as e:
            if "locked" not in str(e) or attempt == tries - 1:
                raise
            time.sleep(5 * (attempt + 1))


def fetch_pages(conn, max_age_days=7, pause=3.0, progress=print):
    """Cache each page's HTML (re-fetched after a week: current coaches change)."""
    for c in CREATE:
        conn.execute(c)
    today = date.today()
    for titles in PAGES.values():
        for title in titles:
            row = conn.execute("SELECT fetched_on FROM wiki_pages WHERE title = ?", (title,)).fetchone()
            if row and (today - date.fromisoformat(row[0])).days < max_age_days:
                continue
            q = urllib.parse.urlencode({"action": "parse", "page": title, "prop": "text|revid",
                                        "format": "json", "formatversion": 2, "redirects": 1})
            d = None
            for attempt in range(4):
                try:
                    d = json.load(urllib.request.urlopen(urllib.request.Request(f"{API}?{q}", headers=UA),
                                                         timeout=30))
                    break
                except urllib.error.HTTPError as e:
                    if e.code != 429 or attempt == 3:
                        progress(f"  couldn't fetch {title}: {e}")
                        break
                    time.sleep(int(e.headers.get("Retry-After") or 0) or 20 * (attempt + 1))
                except Exception as e:
                    progress(f"  couldn't fetch {title}: {e}")
                    break
            if d is None:
                continue
            if "parse" not in d:
                progress(f"  no page: {title}")
                continue
            conn.execute("INSERT OR REPLACE INTO wiki_pages VALUES (?, ?, ?, ?)",
                         (title, today.isoformat(), d["parse"].get("revid"), d["parse"]["text"]))
            _commit(conn)
            time.sleep(pause)


# ------------------------------------------------------------------ parsing

def _num(s):
    s = (s or "").replace(",", "").strip()
    return int(s) if re.fullmatch(r"\d+", s) else None


def clean_name(s):
    s = re.sub(r"[*†‡§^#~+]+", "", s or "")
    s = re.sub(r"\(.*?\)", "", s)
    s = re.sub(r"\b([A-Z])\.\s+(?=[A-Z]\.)", r"\1.", s)     # "P. J. Carlesimo" -> "P.J. Carlesimo"
    return re.sub(r"\s+", " ", s).strip()


def parse_stints(html):
    """Stints in page order: name, term, games, wins, losses (None when blank)."""
    best = []
    for t in tables(html):
        headers = [r["cells"] for r in t if r["header"]]
        if not headers:
            continue
        cols = len(headers[0])
        labels = [" ".join(h[i] for h in headers if i < len(h)).lower() for i in range(cols)]
        name_col = next((i for i, l in enumerate(labels) if "name" in l or "coach" in l), None)
        term_col = next((i for i, l in enumerate(labels) if "term" in l or "tenure" in l or "season" in l
                         and "regular" not in l), None)
        g_col = next((i for i, l in enumerate(labels) if re.search(r"\bgc\b|\bg\b|games", l)
                      and "playoff" not in l), None)
        w_col = next((i for i, l in enumerate(labels) if re.search(r"\bw\b|wins?\b", l)
                      and "playoff" not in l and "%" not in l), None)
        l_col = next((i for i, l in enumerate(labels) if re.search(r"\bl\b|loss", l)
                      and "playoff" not in l and "%" not in l), None)
        if None in (name_col, g_col, w_col, l_col):
            continue
        rows = []
        for r in t:
            if r["header"]:
                continue
            c = r["cells"]
            if len(c) <= max(name_col, g_col, w_col, l_col) or len(set(c)) == 1:
                continue   # short rows, and divider rows naming an earlier city
            name = clean_name(c[name_col])
            if not name or name.lower() in ("totals", "total"):
                continue
            rows.append({"coach": name, "term": c[term_col] if term_col is not None else "",
                         "games": _num(c[g_col]), "wins": _num(c[w_col]), "losses": _num(c[l_col])})
        if len(rows) > len(best):
            best = rows
    return best


# ------------------------------------------------------------------ matching

def term_window(term):
    """(first date, last date) a stint's games can fall in, from its term years:
    '1976–1980' -> 1975-07-01 .. 1980-06-30; 'present' has no end."""
    years = [int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", term or "")]
    if not years:
        return None, None
    # a term is in calendar years: a coach fired in December 2002 coached part of 2002-03
    lo = f"{min(years) - 1}-07-01"
    hi = None if "present" in (term or "").lower() else f"{max(years) + 1}-06-30"
    return lo, hi


def _match(prefix, lo, hi, start, games, wins):
    """Start index nearest `start`, with the whole run inside [lo, hi), whose next
    `games` games hold exactly `wins` wins."""
    best = None
    for s in range(lo, hi - games + 1):
        if prefix[s + games] - prefix[s] == wins and (best is None or abs(s - start) < abs(best - start)):
            best = s
    return best


def align(stints, game_rows):
    """game_rows: one franchise's games in date order with 'win' and 'game_date'.
    Returns stints with start/end indexes and whether the record matched."""
    import bisect
    n = len(game_rows)
    dates = list(game_rows["game_date"])
    prefix = [0]
    for w in game_rows["win"]:
        prefix.append(prefix[-1] + int(w))
    out, pos = [], 0
    for st in stints:
        st = dict(st)
        g, w = st["games"], st["wins"]
        d_lo, d_hi = term_window(st["term"])
        lo = bisect.bisect_left(dates, d_lo) if d_lo else 0
        hi = bisect.bisect_right(dates, d_hi) if d_hi else n
        consistent = g and w is not None and (st["losses"] is None or g == w + st["losses"])
        s_lo, s_hi = max(lo, pos - SEARCH), min(hi, pos + SEARCH + (g or 0))
        s = _match(prefix, s_lo, s_hi, pos, g, w) if consistent and s_lo < s_hi else None
        if s is not None:
            st.update(start=s, end=s + g, matched=True)
            pos = s + g
        else:
            st.update(start=None, end=None, matched=False, window_start=lo, window_end=hi)
            # where it should have ended: its own game count, but not past its term
            # (pages count ABA and NBL games the NBA's logs don't have)
            pos = min(pos + (g or 0), hi) if g else pos
        out.append(st)

    # fill unconfirmed stints into the gaps between confirmed ones, in order
    i = 0
    while i < len(out):
        if out[i]["matched"]:
            i += 1
            continue
        j = i
        while j < len(out) and not out[j]["matched"]:
            j += 1
        lo = out[i - 1]["end"] if i > 0 else 0
        hi = out[j]["start"] if j < len(out) else n
        run = out[i:j]
        cur = lo
        for k, r in enumerate(run):
            last = k == len(run) - 1
            # never outside its term window (an ABA-era stint gets no NBA games)
            begin = max(cur, r.get("window_start", 0))
            stop = min(r.get("window_end", hi), hi)
            if last:
                end = stop
            else:
                end = min(begin + (r["games"] or 0), stop)
            r.update(start=begin, end=max(end, begin))
            cur = max(cur, r["end"])
        i = j
    # the current coach's page record stops at the last edit: give him the rest
    if out and out[-1]["matched"] and "present" in (out[-1]["term"] or "").lower():
        out[-1]["end"] = n
    return out


def build(conn, progress=print):
    """coach_games(season, game_id, game_date, team_id, team, coach, win) and
    coach_stints(team_id, coach, term, first_date, last_date, games, wins, losses,
    page_games, page_wins, page_losses, matched)."""
    from engine import team_seasons as T
    games = T.load(conn)
    games = games.dropna(subset=["wl"]).sort_values(["team_id", "game_date", "game_id"])
    games["win"] = (games["wl"] == "W").astype(int)
    pages = dict(conn.execute("SELECT title, html FROM wiki_pages").fetchall())
    all_games, all_stints = [], []
    for team_id, titles in PAGES.items():
        stints, seen = [], set()
        for title in titles:
            for st in parse_stints(pages.get(title, "")):
                key = (st["coach"], st["term"], st["games"])
                if key not in seen:       # the Thunder page repeats the SuperSonics list
                    seen.add(key)
                    stints.append(st)
        g = games[games["team_id"] == team_id].reset_index(drop=True)
        if g.empty or not stints:
            progress(f"  {team_id}: no {'games' if g.empty else 'stints'}")
            continue
        for st in align(stints, g):
            if st["start"] is None or st["end"] <= st["start"]:
                continue
            chunk = g.iloc[st["start"]:st["end"]].assign(coach=st["coach"], confirmed=bool(st["matched"]))
            all_games.append(chunk[["season", "game_id", "game_date", "team_id", "team", "coach", "win",
                                    "plus_minus", "confirmed"]])
            all_stints.append({
                "team_id": team_id, "team": chunk["team"].iloc[-1], "coach": st["coach"], "term": st["term"],
                "first_date": chunk["game_date"].iloc[0], "last_date": chunk["game_date"].iloc[-1],
                "games": len(chunk), "wins": int(chunk["win"].sum()), "losses": int(len(chunk) - chunk["win"].sum()),
                "page_games": st["games"], "page_wins": st["wins"], "page_losses": st["losses"],
                "matched": bool(st["matched"])})
    cg = pd.concat(all_games, ignore_index=True)
    # overlapping stints: a game belongs to the confirmed one
    cg = (cg.sort_values("confirmed", ascending=False)
            .drop_duplicates(["team_id", "game_id"]).sort_values(["team_id", "game_date"]))
    cs = pd.DataFrame(all_stints)
    cg.to_sql("coach_games", conn, if_exists="replace", index=False)
    cs.to_sql("coach_stints", conn, if_exists="replace", index=False)
    _commit(conn)
    return cs


def load(conn):
    """(coach games, coach stints), cached until either table changes."""
    from engine.frames import cached
    return cached(conn, "coaches", ["coach_games", "coach_stints"], lambda: _load(conn))


def _load(conn):
    from engine.frames import read_table
    try:
        return (read_table(conn, "coach_games"), pd.read_sql("SELECT * FROM coach_stints", conn))
    except Exception:
        return pd.DataFrame(), pd.DataFrame()
