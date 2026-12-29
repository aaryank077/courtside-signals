"""What the private desk published: one file, published.json, in the desk's own data
repository. This site can only read it.

    COURTSIDE_EDITORIAL_REPO    owner/name of the data repository
    COURTSIDE_EDITORIAL_TOKEN   a fine-grained token: read that repository's contents, nothing else

It's looked for at most once a minute, only while there are visitors, in the
background: nobody waits for it. If it can't be read, the last copy stays. Until there
has been one, the site shows what the built-in desk saved (engine/desk_store.py), or its own.

    rankings {monday: {intro, notes}}, questions {monday: [{q, why}]}, notes, stories,
    site_stories {hide, feature}, headlines {hidden, pinned, fixed}, site {text, style, look, sections}

The rankings' order isn't in it. That's the model's, and nothing here can change it.
"""

import base64
import json
import os
import threading
import time
import urllib.request
from datetime import datetime

from engine import look, scheduled as S

FILE = "published.json"
FORMAT = 1
FRESH = 60
EMPTY = {"hide": [], "feature": []}


class Reader:
    def __init__(self, repo, token, opener=urllib.request.urlopen):
        self.url = f"https://api.github.com/repos/{repo}/contents/{FILE}" if repo and token else None
        self.token, self.open = token, opener
        self.shape, self.sha, self.at = None, None, 0.0
        self.checking = threading.Lock()

    def _call(self, url):
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {self.token}", "Accept": "application/vnd.github+json", "User-Agent": "courtside-signals"})
        with self.open(req, timeout=15) as r:
            return json.loads(r.read())

    def refresh(self):
        """Read it once. Raises, keeping the copy here, when it isn't one this site can use."""
        got = self._call(self.url)
        if got["sha"] == self.sha:
            return
        if not got.get("content"):              # over a megabyte, GitHub sends it another way
            got["content"] = self._call(self.url.rsplit("/contents/", 1)[0] + f"/git/blobs/{got['sha']}")["content"]
        self.use(json.loads(base64.b64decode(got["content"])))
        self.sha = got["sha"]

    def use(self, file):
        if not isinstance(file, dict) or file.get("format") != FORMAT:
            raise ValueError(f"it's format {file.get('format') if isinstance(file, dict) else '?'}, and this site reads {FORMAT}")
        self.shape = _shape(file)               # a part that can't be read stops here, with the last copy in place

    def get(self):
        """The newest copy here, in the built-in desk's layout, or None if there has never been one."""
        if self.url and time.time() - self.at > FRESH and self.checking.acquire(blocking=False):
            self.at = time.time()

            def check():
                try:
                    self.refresh()
                except Exception as e:
                    print(f"  [editorial] kept the last copy: {e}", flush=True)
                finally:
                    self.checking.release()
            threading.Thread(target=check, daemon=True, name="editorial").start()
        return self.shape


def _story(x):
    settings = {k: x.get(k) or "" for k in ("title", "kicker", "summary", "big", "small", "ask", "date")}
    return {"id": x["id"], "publish": datetime.fromisoformat(x["publish"]), "until": datetime.fromisoformat(x["until"]) if x.get("until") else None,
            "finding": S.finding(x["id"], {**settings, "teams": ", ".join(x.get("teams") or [])}, S.blocks(x["text"]))}


def _each(found, make):
    """One that can't be read is left out, so it can't take the others down."""
    out = []
    for x in found or []:
        try:
            out.append(make(x))
        except (KeyError, ValueError, TypeError) as e:
            print(f"  [editorial] skipped one: {e!r}", flush=True)
    return out


def _note(n):
    S.blocks(n["text"])
    datetime.fromisoformat(n["starts"])
    return {**{k: n.get(k) for k in ("id", "title", "text", "starts", "ends")}, "where": n.get("where") or "home", "teams": n.get("teams") or [], "status": "published"}


def _shape(f):
    try:
        site = look.clean(f["site"]) if f.get("site") else None
    except look.LookError as e:
        print(f"  [editorial] the site keeps its own words and look: {e}", flush=True)
        site = None
    return {"rankings": {w: {"live": {"intro": x.get("intro") or "", "notes": x.get("notes") or {}}} for w, x in (f.get("rankings") or {}).items()},
            "questions": {w: {"live": x} for w, x in (f.get("questions") or {}).items()},
            "notes": _each(f.get("notes"), _note), "stories": _each(f.get("stories"), _story),
            "site_stories": {**EMPTY, **(f.get("site_stories") or {})}, "headlines": f.get("headlines") or {}, "site": site, "published_at": f.get("published_at")}


READER = Reader((os.environ.get("COURTSIDE_EDITORIAL_REPO") or "").strip(), (os.environ.get("COURTSIDE_EDITORIAL_TOKEN") or "").strip())


def published():
    """The published file as read, or {} when the desk hasn't published to this site."""
    return READER.get() or {}


# ---------------------------------------------------------------- headlines

def _title(s):
    return s.get("short_title") or s.get("source_title") or s.get("question")      # how the page groups them


def headlines(signals, choices=None, now=None):
    """The day's headlines with the editor's choices: some hidden, some first, some asking something else."""
    c = published().get("headlines") if choices is None else choices
    if not c or not isinstance(signals, list):
        return signals
    now = now or datetime.now(S.EASTERN)
    pinned = [p for p in c.get("pinned") or [] if datetime.fromisoformat(p["until"]) > now]
    hidden, first = {h["title"] for h in c.get("hidden") or []}, {p["title"]: [] for p in pinned}
    fixed = {(f["title"], f["was"].lower()): f["now"] for f in c.get("fixed") or []}
    rest = []
    for s in signals:
        t = _title(s)
        if t in hidden:
            continue
        s = {**s, "question": fixed.get((t, s["question"].lower()), s["question"])}
        first[t].append(s) if t in first else rest.append(s)
    for p in pinned:                    # the news feed dropped it; the pin keeps it
        first[p["title"]] = first[p["title"]] or [{"question": q, "category": "", "kind": "pinned", "source_title": p["title"], "short_title": p["title"], "source_url": p.get("url") or "",
                                                   "score": 0, "mentions": 1, "source": "news", "outlet": p.get("outlet") or "ESPN", "outlets": []} for q in p.get("questions") or []]
    return [s for p in pinned for s in first[p["title"]]] + rest


# ---------------------------------------------------------------- the page: its words, look and home page order

def page(text, site):
    """web/index.html with the editor's choices. Elements marked data-edit take new words, and
    sections marked data-home take their place in the order; everything else is as written."""
    import re
    if not site:
        return text
    new = site["text"]

    def words(m):
        id = m[3]
        return f'{m[1]} data-set{m[4]}{look.markup(new[id])}</{m[2]}>' if id in new else m[0]
    text = re.sub(r'(<(\w+)[^>]*? data-edit="(\w+)")([^>]*>).*?</\2>', words, text, flags=re.S)
    if new.get("brand"):
        text = text.replace("<title>Courtside</title>", f"<title>{look.markup(new['brand'])}</title>", 1)
    if site["sections"]:
        found = {m[1]: m for m in re.finditer(r'<section [^>]*data-home="(\w+)".*?</section>', text, re.S)}
        order = [s for s in site["sections"] if s["id"] in found]
        slots = sorted(found.values(), key=lambda m: m.start())
        answer = re.search(r'<section [^>]*id="result".*?</section>\n?', text, re.S)      # shows alone with the question box: always after it
        if len(order) == len(slots) and answer:
            put = [found[s["id"]][0] if s["show"] else found[s["id"]][0].replace("<section ", "<section data-off ", 1) for s in order]
            put[-1] += "\n\n  " + answer[0].rstrip()
            spans = sorted([(m.start(), m.end(), p) for m, p in zip(slots, put)] + [(answer.start(), answer.end(), "")], reverse=True)
            for a, b, p in spans:
                text = text[:a] + p + text[b:]
    fonts, css = look.fonts(site), look.css(site)
    extra = (f'<link href="{fonts.replace("&", "&amp;")}" rel="stylesheet">\n' if fonts else "") + f"<style>\n[data-off] {{ display: none !important; }}\n{css}\n</style>\n"
    return text.replace("</head>", extra + "</head>", 1)
