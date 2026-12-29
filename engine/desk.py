"""What the editor adds to the site: an intro and notes on the week's power rankings,
the questions of the week, and short notes. The desk (/desk) writes it, this file
checks it and puts it on the page.

The ranking's order is the model's and can't be changed here or anywhere else: only words
are added around it.

    rankings[monday]   {draft, live, at}     intro, notes {team: text}
    questions[monday]  {draft, live, at}     [{q, why}]
    notes              [{id, title, text, where, teams, starts, ends, status}]
    posts              [{id, url, site, author, text, questions, ...}]   (engine/desk_room.py)

Drafts are only seen at the desk. What's live belongs to its week: on the next
Monday the new ranking starts clean and last week's questions leave the home page.
"""

import re
import secrets
from datetime import datetime, timedelta

from engine import scheduled as S
from engine.desk_store import STORE, DeskError
from engine.vocab import TEAMS

QUESTIONS = 6
LIMITS = {"intro": 600, "why": 220, "team note": 400, "title": 90, "note": 2500, "question": 140}
PLACES = {"home": "Home page", "rankings": "Power rankings"}


def now():
    return datetime.now(S.EASTERN)


def monday(at=None, ahead=0):
    d = (at or now()).date()
    return (d - timedelta(days=d.weekday()) + timedelta(days=7 * ahead)).isoformat()


def _text(value, name):
    value = re.sub(r"[ \t]+", " ", str(value or "").replace("\r\n", "\n")).strip()
    if len(value) > LIMITS[name]:
        raise DeskError(f"That {name} is {len(value)} characters; the most is {LIMITS[name]}.")
    return value


def _week(value):
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(value or "")) or datetime.fromisoformat(value).weekday():
        raise DeskError("That week isn't a Monday.")
    return value


# ---------------------------------------------------------------- the rankings

def clean_rankings(given, publishing):
    """The words around the ranking. Its order is the model's, and nothing here changes it."""
    notes = {}
    for team, text in (given.get("notes") or {}).items():
        text = _text(text, "team note")
        if team in TEAMS and text:
            notes[team] = text
    return {"intro": _text(given.get("intro"), "intro"), "notes": notes}


def shown():
    """What readers get: the private desk's file once there is one (engine/editorial.py), else what's saved here."""
    from engine import editorial
    return editorial.published() or STORE.get()


def apply(power, doc=None):
    """The power rankings as readers see them: the published weeks' intro and team notes
    added, the order and every number as they were. Returns the same object when there's nothing to add."""
    saved = ((shown() if doc is None else doc).get("rankings") or {})
    if not power or not power.get("teams"):
        return power
    live = {m: w["live"] for m, w in saved.items() if w.get("live")}
    if not any(w["monday"] in live for w in power.get("weeks") or []):
        return power
    return {**power, "weeks": [_noted(w, live[w["monday"]]) if w["monday"] in live else w for w in power["weeks"]]}


def _noted(week, e):
    # a move saved before the order was fixed counts for nothing
    return {**week, "editor": {"intro": S.blocks(e["intro"]) if e.get("intro") else [], "notes": e.get("notes") or {}}}


# ---------------------------------------------------------------- questions and notes

def clean_questions(given):
    out = []
    for x in given or []:
        q = _text(x.get("q"), "question")
        if q and q.lower() not in {o["q"].lower() for o in out}:
            out.append({"q": q[0].upper() + q[1:], "why": _text(x.get("why"), "why")})
    if len(out) > QUESTIONS:
        raise DeskError(f"The home page fits {QUESTIONS} questions a week.")
    return out


def clean_note(given):
    given = {**given, **{k: str(given.get(k) or "")[:16] for k in ("starts", "ends")}}      # to the minute, Eastern
    text, title = _text(given.get("text"), "note"), _text(given.get("title"), "title")
    where = given.get("where") if given.get("where") in PLACES else "home"
    teams = list(dict.fromkeys(given.get("teams") or []))
    wrong = [str(t) for t in teams if t not in TEAMS]
    if wrong:
        raise DeskError(f"There's no team called {', '.join(wrong)}. Use the three-letter codes, like SAS or NYK.")
    try:
        start = S.when(given["starts"].replace("T", " ")) if given.get("starts") else None
        end = S.when(given["ends"].replace("T", " ")) if given.get("ends") else None
        if text:
            S.blocks(text)
    except S.StoryError as e:
        raise DeskError(str(e)[0].upper() + str(e)[1:] + ".") from e
    if end and end <= (start or now()):
        raise DeskError("The note would end before it's up.")
    return {"title": title, "text": text, "where": where, "teams": teams,
            "starts": start.isoformat() if start else None, "ends": end.isoformat() if end else None}


def note_state(n, at=None):
    at = at or now()
    if n.get("status") != "published":
        return "draft"
    if n.get("ends") and datetime.fromisoformat(n["ends"]) <= at:
        return "over"
    return "waiting" if datetime.fromisoformat(n["starts"]) > at else "live"


def public(doc=None, at=None):
    """What readers get besides the rankings: this week's questions, and the notes that are up."""
    doc, at = shown() if doc is None else doc, at or now()
    notes = [n for n in doc.get("notes") or [] if note_state(n, at) == "live"]
    week = (doc.get("questions") or {}).get(monday(at)) or {}
    return {**({"published_at": doc["published_at"]} if doc.get("published_at") else {}), "questions": week.get("live") or [],
            "notes": [{"id": n["id"], "title": n["title"], "blocks": S.blocks(n["text"]), "where": n["where"], "teams": n["teams"], "at": n["starts"]}
                      for n in sorted(notes, key=lambda n: n["starts"], reverse=True)]}


# ---------------------------------------------------------------- saving

def save_week(kind, given, publish):
    """The draft of a week's rankings or questions, and with publish, what readers see."""
    week = _week(given.get("monday"))
    draft = clean_rankings(given.get("draft") or {}, publish) if kind == "rankings" else clean_questions(given.get("draft"))
    if publish and kind == "questions" and not draft:
        raise DeskError("Pick at least one question first.")

    def edit(doc):
        w = doc.setdefault(kind, {}).setdefault(week, {})
        w["draft"] = draft
        if publish:
            w["live"], w["at"] = draft, now().isoformat(timespec="minutes")
        return w
    return STORE.change(edit, f"{'Publish' if publish else 'Save'} {kind} for {week}")


def unpublish_week(kind, week):
    week = _week(week)

    def edit(doc):
        w = doc.setdefault(kind, {}).setdefault(week, {})
        w["live"], w["at"] = None, None
        return w
    return STORE.change(edit, f"Take down {kind} for {week}")


def save_note(given, publish):
    note = clean_note(given)
    if publish and not note["text"]:
        raise DeskError("The note is empty.")

    def edit(doc):
        notes = doc.setdefault("notes", [])
        old = next((n for n in notes if n["id"] == given.get("id")), None)
        new = {**(old or {"id": secrets.token_hex(4)}), **note, "status": "published" if publish else "draft", "saved": now().isoformat(timespec="minutes")}
        if publish and not new["starts"]:
            new["starts"] = now().isoformat(timespec="minutes")
        if old:
            notes[notes.index(old)] = new
        else:
            notes.insert(0, new)
        return new
    return STORE.change(edit, f"{'Publish' if publish else 'Save'} a note")


def delete(kind, id):
    def edit(doc):
        doc[kind] = [x for x in doc.get(kind) or [] if x["id"] != id]
    if kind not in ("notes", "posts"):
        raise DeskError("There's nothing like that to delete.")
    STORE.change(edit, f"Delete one of the {kind}")
