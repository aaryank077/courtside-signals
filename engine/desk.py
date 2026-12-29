"""What the editor adds to the site: changes and notes on the week's power rankings,
the questions of the week, and short notes. The desk (/desk) writes it, this file
checks it and puts it on the page.

The model's ranking is never overwritten. A team the editor moved says so on the
page, with the model's place and the reason, and the weekly log (playoff_model.log)
keeps the model's own order, so its record stays the model's.

    rankings[monday]   {draft, live, at}     intro, moves [{team, to, why}], notes {team: text}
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
    moves, notes = [], {}
    for m in given.get("moves") or []:
        team, to = m.get("team"), m.get("to")
        if team not in TEAMS or not isinstance(to, int) or not 1 <= to <= 30:
            raise DeskError("A move needs a team and a place from 1 to 30.")
        why = _text(m.get("why"), "why")
        if publishing and not why:
            raise DeskError(f"Say why the {_nick(team)} moved. Readers see the reason next to the model's place.")
        moves.append({"team": team, "to": to, "why": why})
    if len({m["team"] for m in moves}) < len(moves) or len({m["to"] for m in moves}) < len(moves):
        raise DeskError("Two moves clash: each needs its own team and its own place.")
    for team, text in (given.get("notes") or {}).items():
        text = _text(text, "team note")
        if team in TEAMS and text:
            notes[team] = text
    return {"intro": _text(given.get("intro"), "intro"), "moves": moves, "notes": notes}


def _nick(team):
    from engine.next_questions import nick
    return nick(team)


def order(teams, moves):
    """Team codes, best first, with the moved ones in their places and the rest in the model's order."""
    to = {m["team"]: m["to"] for m in moves if m["team"] in teams}
    out = [t for t in teams if t not in to]
    for t in sorted(to, key=to.get):
        out.insert(to[t] - 1, t)
    return out


def apply(power, doc=None):
    """The power rankings as readers see them: the published weeks' moves and notes added.
    Returns the same object when there's nothing to add."""
    saved = ((STORE.get() if doc is None else doc).get("rankings") or {})
    if not power or not power.get("teams"):
        return power
    live = {m: w["live"] for m, w in saved.items() if w.get("live")}
    if not live or not any(w["monday"] in live for w in power.get("weeks") or []):
        return power
    weeks = [_edited(w, live[w["monday"]]) if w["monday"] in live else w for w in power["weeks"]]
    top = weeks[0]
    rank = {row[0]: i for i, row in enumerate(top["teams"], 1)}
    tier = {row[0]: row[2] for row in top["teams"]}
    was = {row[0]: i for i, row in enumerate(weeks[1]["teams"], 1)} if len(weeks) > 1 else {}
    teams = sorted(({**t, "rank": rank[t["team"]], "tier": tier[t["team"]], "was": was.get(t["team"]),
                     **({"model_rank": t["rank"]} if rank[t["team"]] != t["rank"] else {})} for t in power["teams"]), key=lambda t: t["rank"])
    return {**power, "teams": teams, "weeks": weeks}


def edited():
    """Whether any week's rankings have published changes."""
    return any(w.get("live") for w in (STORE.get().get("rankings") or {}).values())


def _edited(week, e):
    rows = {r[0]: r for r in week["teams"]}
    model = [r[0] for r in week["teams"]]
    ranked = order(model, e["moves"])
    tier = tiers_after(model, {t: rows[t][2] for t in model}, e["moves"])
    place = {t: i for i, t in enumerate(model, 1)}
    said = {m["team"]: {"model": place[m["team"]], "why": m["why"]} for m in e["moves"] if m["team"] in place and place[m["team"]] != m["to"]}
    return {**week, "teams": [[t, rows[t][1], tier[t], *rows[t][3:]] for t in ranked],
            "editor": {"intro": S.blocks(e["intro"]) if e["intro"] else [], "moves": said, "notes": e["notes"]}}


def tiers_after(model, tier, moves):
    """{team: tier} once the moves are made. Teams that weren't moved keep theirs."""
    moved, ranked = {m["team"] for m in moves}, order(model, moves)
    place, out, last = {t: i for i, t in enumerate(model)}, {}, 0
    for i, t in enumerate(ranked):
        near = tier[t]
        if t in moved and place[t] != i:
            side = ranked[i + 1:] if i < place[t] else ranked[:i][::-1]
            near = next((tier[x] for x in side if x not in moved), near)
        last = out[t] = max(near or 0, last)
    return out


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
    doc, at = STORE.get() if doc is None else doc, at or now()
    notes = [n for n in doc.get("notes") or [] if note_state(n, at) == "live"]
    week = (doc.get("questions") or {}).get(monday(at)) or {}
    return {"questions": week.get("live") or [],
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
