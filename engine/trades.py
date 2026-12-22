"""Trades: read from the news, merged into one clean deal, then broken down.

A deal is a list of moves (player, from, to) plus picks (what, to), so two- and
three-team trades are the same thing. Reports come in two shapes:

    "The Nuggets are trading Aaron Gordon, Zeke Nnaji and a 2031 first-round
     pick to the Clippers for Rui Hachimura, Derrick Jones Jr. and Kris Dunn"
    "The Pistons get Cam Johnson; the Nets get Jaden Ivey and a second; the
     Kings get ..."  (three-team deals are usually written this way)

Each hourly headline refresh (engine/discourse.py) reads every trade report,
merges it into the deal it belongs to (same teams and at least one shared
player), keeps every detail the reports agree on and drops a player whose
destination conflicts between reports (noted in "conflicts"), stores one deal
per trade (`trade_deals`) and rebuilds its breakdown then, so a card opens
instantly. Bare surnames ("Jones") are matched against both teams' rosters,
so a report still reads after NBA.com has moved the players.

The breakdown (analyze): what each team gets (the best player, rotation
minutes, value over replacement, picks), the main players straight up in a
two-team deal, and each team's weak spots this season (four factors and
three-point shooting, ranked) with whether its incoming players help there.
Value is Basketball-Reference's BPM and VORP over this season and last; picks
are listed, not valued.
"""

import json
import re
from datetime import datetime

import pandas as pd

from engine.vocab import CURRENT_SEASON, TEAMS

PICK = re.compile(r"\b(\d{4}\s+)?(first|second|1st|2nd)[- ]round (draft )?picks?\b|\bpicks?\b|\bswap|\bseconds?\b(?! (half|quarter))", re.I)
GETS = r"(?:get|gets|getting|receive|receives|receiving|acquire|acquires|acquiring|land|lands|add|adds)"


def _teams_in(text):
    """Teams named in the text, in order of first mention."""
    low = text.lower()
    hits = []
    for abbr, words in TEAMS.items():
        for w in words:
            m = re.search(rf"\b{re.escape(w)}\b", low)
            if m:
                hits.append((m.start(), abbr))
                break
    return [a for _, a in sorted(hits)]


def _place(text, context):
    """A team from a name or city ("Kings", "Sacramento"); "Los Angeles" / "LA"
    is whichever LA team the report mentions, if only one is."""
    team = _team_in(text)
    if team:
        return team
    if re.search(r"\b(los angeles|l\.?a\.?)\b", text, re.I):
        la = [t for t in _teams_in(context) if t in ("LAL", "LAC")]
        return la[0] if len(la) == 1 else None
    return None


def _team_in(text):
    t = _teams_in(text)
    return t[0] if t else None


def _split(items):
    parts = re.split(r",\s*(?:and\s+)?|;\s*|\s+and\s+|\s+plus\s+", items.strip().rstrip("."))
    return [p.strip() for p in parts if p.strip()]


def _clean(text):
    t = re.sub(r"^\s*\[[^\]]*\]\s*", "", text)          # "[Charania]"
    t = re.sub(r"^\s*(breaking|report|sources?)\s*:\s*", "", t, flags=re.I)
    return re.split(r",?\s+sources?\b|\s+per\s+sources|\s+source\s+(says|tells)", t, flags=re.I)[0]


def _rosters():
    """{player name: team} for this season (league_stats)."""
    import sqlite3
    from engine.handlers import DB_PATH
    try:
        conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
        try:
            rows = conn.execute("SELECT player_name, team_abbreviation FROM league_stats").fetchall()
        finally:
            conn.close()
    except sqlite3.Error:
        return {}
    return dict(rows)


def _resolve(items, teams, rosters):
    """Player names in a list of items; a bare surname is matched against the
    rosters of the trade's teams (sending team first), so it reads before and
    after NBA.com moves the players."""
    from engine.parser import _find_players, normalize
    names = []
    for it in items:
        if PICK.search(it):
            continue
        found, _, _ = _find_players(normalize(it))
        in_deal = [n for n in found if rosters.get(n) in teams]
        if in_deal or (found and len(it.split()) > 1):
            names += in_deal or found
            continue
        last = normalize(it).replace(" jr", "").split()[-1] if it.split() else ""
        for team in teams:
            mates = [n for n, t in rosters.items()
                     if t == team and normalize(n).replace(" jr", "").split()[-1:] == [last]]
            if len(mates) == 1:
                names.append(mates[0])
                break
        else:
            names += found
    return list(dict.fromkeys(names))


def parse(text):
    """The deal in a report, or None: {"teams", "moves": [{player, from, to}],
    "picks": [{what, to}], "sources": [text]}."""
    t = _clean(text)
    rosters = _rosters()
    # "X are trading A, B to Y for C, D"
    m = re.search(r"^(?P<from>.+?)\s+(?:are|is|have agreed to|agreed to|will be)?\s*(?:trading|trade|send(?:ing)?|deal(?:ing)?)\s+"
                  r"(?P<out>.+?)\s+to\s+(?:the\s+)?(?P<to>.+?)\s+(?:for|in exchange for)\s+(?P<in>.+)$", t, re.I)
    if m:
        a, b = _team_in(m.group("from")), _team_in(m.group("to"))
        if a and b and a != b:
            out_items, in_items = _split(m.group("out")), _split(m.group("in"))
            out_p, in_p = _resolve(out_items, [a, b], rosters), _resolve(in_items, [b, a], rosters)
            picks = [{"what": i, "to": b} for i in out_items if PICK.search(i)] + \
                    [{"what": i, "to": a} for i in in_items if PICK.search(i)]
            if (out_p or any(p["to"] == b for p in picks)) and (in_p or any(p["to"] == a for p in picks)):
                if not _misread(out_items + in_items, out_p + in_p):
                    moves = [{"player": n, "from": a, "to": b} for n in out_p] + \
                            [{"player": n, "from": b, "to": a} for n in in_p]
                    return _deal([a, b], moves, picks, text)
    # "the Lakers are sending A to the Kings, the Kings are sending B to the
    # Nuggets ..." (a chain of sends, any number of teams)
    sends = re.findall(r"(?:the\s+)?([A-Za-z0-9 .]+?)\s+(?:are|is|will be)?\s*(?:sending|send|sends|shipping|ships|trading|trades)\s+"
                       r"(.+?)\s+to\s+(?:the\s+)?([A-Za-z0-9 .]+?)(?=,|;|\.|\s+and\s+the\s|\s+while\s|$)", t, re.I)
    chain = [(_place(f, t), items, _place(to, t)) for f, items, to in sends]
    chain = [(f, items, to) for f, items, to in chain if f and to and f != to]
    if len(chain) >= 2:
        teams = list(dict.fromkeys([x for f, _, to in chain for x in (f, to)]))
        moves, picks, all_items, names = [], [], [], []
        for f, items, to in chain:
            parts = _split(items)
            all_items += parts
            for n in _resolve(parts, [f, to], rosters):
                moves.append({"player": n, "from": f, "to": to})
                names.append(n)
            picks += [{"what": i, "to": to} for i in parts if PICK.search(i)]
        if moves and not _misread(all_items, names):
            return _deal(teams, moves, picks, text)
    # "... three-team trade sending A to Sacramento, B to Los Angeles and C to Denver"
    m = re.search(r"\b(?:sending|sends|send|shipping|ships|with)\s+(.+)$", t, re.I)
    if m and len(_teams_in(t)) >= 2:
        legs = re.findall(r"(.+?)\s+to\s+(?:the\s+)?([A-Za-z .]+?)(?:,\s*(?:and\s+)?|\s+and\s+|;|$)", m.group(1))
        legs = [(items, _place(to, t)) for items, to in legs]
        legs = [(items, to) for items, to in legs if to]
        if len(legs) >= 2:
            teams = list(dict.fromkeys(_teams_in(t) + [to for _, to in legs]))
            moves, picks, all_items, names = [], [], [], []
            for items, to in legs:
                parts = _split(items)
                all_items += parts
                for n in _resolve(parts, [x for x in teams if x != to] + [to], rosters):
                    src = rosters.get(n)
                    moves.append({"player": n, "from": src if src != to else None, "to": to})
                    names.append(n)
                picks += [{"what": i, "to": to} for i in parts if PICK.search(i)]
            if moves and not _misread(all_items, names):
                return _deal(teams, moves, picks, text)
    # "the Pistons get A; the Nets get B and a second; the Kings get C"
    clauses = re.findall(rf"(?:the\s+)?([A-Za-z0-9 .]+?)\s+{GETS}\s+(.+?)(?=(?:[;.]|,?\s+(?:while|and|with)\s+the\s+[A-Za-z0-9 .]+?\s+{GETS}\b)|$)",
                         t, re.I)
    gets = [(_team_in(team), items) for team, items in clauses if _team_in(team)]
    if len(gets) >= 2:
        teams = list(dict.fromkeys(tm for tm, _ in gets))
        moves, picks, all_items, names = [], [], [], []
        for to, items in gets:
            parts = _split(items)
            all_items += parts
            for n in _resolve(parts, [x for x in teams if x != to] + [to], rosters):
                src = rosters.get(n)
                moves.append({"player": n, "from": src if src != to else None, "to": to})
                names.append(n)
            picks += [{"what": i, "to": to} for i in parts if PICK.search(i)]
        if moves and not _misread(all_items, names):
            return _deal(teams, moves, picks, text)
    return None


def _misread(items, names):
    from engine.parser import normalize
    unread = [i for i in items if not PICK.search(i)
              and not any(normalize(n).replace(" jr", "").split()[-1] in normalize(i) for n in names)]
    return bool(unread) and len(unread) >= len(items) / 2


def _deal(teams, moves, picks, text):
    now = datetime.now().isoformat(timespec="seconds")
    return {"teams": teams, "moves": moves, "picks": picks, "sources": [text.strip()],
            "conflicts": [], "first_seen": now, "updated": now}


# ---------------------------------------------------------------- merging

def _pick_key(what):
    return re.sub(r"\b(a|an|the|one|via|from|draft|pick|picks|round)\b|[^a-z0-9]", "", what.lower())


def same_deal(a, b):
    """Two reports of one trade: at least two teams in common and a shared
    player (or, with no players named, the same teams)."""
    if len(set(a["teams"]) & set(b["teams"])) < 2:
        return False
    pa, pb = {m["player"] for m in a["moves"]}, {m["player"] for m in b["moves"]}
    return bool(pa & pb) or not (pa and pb)


def merge(old, new):
    """One deal from two reports: every move and pick either report has; a
    player the reports send to different teams is dropped and noted."""
    deal = json.loads(json.dumps(old))
    deal["teams"] = list(dict.fromkeys(old["teams"] + new["teams"]))
    by_player = {m["player"]: m for m in deal["moves"]}
    for m in new["moves"]:
        have = by_player.get(m["player"])
        if have is None:
            if m["player"] not in deal["conflicts"]:
                deal["moves"].append(m)
                by_player[m["player"]] = m
        elif have["to"] != m["to"]:
            deal["moves"] = [x for x in deal["moves"] if x["player"] != m["player"]]
            by_player.pop(m["player"])
            deal["conflicts"].append(m["player"])
        elif not have.get("from") and m.get("from"):
            have["from"] = m["from"]
    keys = {(_pick_key(p["what"]), p["to"]) for p in deal["picks"]}
    for p in new["picks"]:
        k = (_pick_key(p["what"]), p["to"])
        if k not in keys and not any(k[0] in kk or kk in k[0] for kk, to in keys if to == p["to"] and kk):
            deal["picks"].append(p)
            keys.add(k)
    deal["sources"] = list(dict.fromkeys(old["sources"] + new["sources"]))
    deal["updated"] = datetime.now().isoformat(timespec="seconds")
    return deal


def _table(conn):
    conn.execute("CREATE TABLE IF NOT EXISTS trade_deals "
                 "(id INTEGER PRIMARY KEY, deal TEXT, analysis TEXT, analyzed TEXT)")


def store(conn, deal):
    """Merge a report into the deal it belongs to (or start one); rebuild the
    breakdown when the deal changed. Returns the stored deal."""
    _table(conn)
    for rid, blob in conn.execute("SELECT id, deal FROM trade_deals ORDER BY id DESC").fetchall():
        old = json.loads(blob)
        if same_deal(old, deal):
            if deal["sources"][0] in old["sources"]:
                return old                         # this report is already in
            merged = merge(old, deal)
            conn.execute("UPDATE trade_deals SET deal = ? WHERE id = ?", (json.dumps(merged), rid))
            conn.commit()
            _analyze_stored(conn, rid, merged)
            return merged
    cur = conn.execute("INSERT INTO trade_deals (deal) VALUES (?)", (json.dumps(deal),))
    conn.commit()
    _analyze_stored(conn, cur.lastrowid, deal)
    return deal


ANALYSIS_VERSION = 3   # bump when the breakdown changes, so stored ones are rebuilt


def _analyze_stored(conn, rid, deal):
    try:
        out = analyze(conn, deal)
    except Exception:
        return
    blob = {"v": ANALYSIS_VERSION, "answer": out["answer"], "analysis": out["analysis"], "chart": out["chart"],
            "table": out["table"].to_dict("records")}
    conn.execute("UPDATE trade_deals SET analysis = ?, analyzed = ? WHERE id = ?",
                 (json.dumps(blob, default=str), datetime.now().isoformat(timespec="seconds"), rid))
    conn.commit()


def find(conn, players):
    """(deal, stored breakdown or None) for the latest deal with all these players."""
    try:
        _table(conn)
        rows = conn.execute("SELECT deal, analysis FROM trade_deals ORDER BY id DESC").fetchall()
    except Exception:
        return None, None
    for blob, analysis in rows:
        d = json.loads(blob)
        everyone = {m["player"] for m in d["moves"]}
        if all(p in everyone for p in players):
            ready = json.loads(analysis) if analysis else None
            if ready and ready.get("v") != ANALYSIS_VERSION:
                ready = None             # built by an older version: the caller rebuilds it
            return d, ready
    return None, None


def main_player(deal):
    """The name a card uses: "Grade the Aaron Gordon trade"."""
    return deal["moves"][0]["player"] if deal["moves"] else None


# ---------------------------------------------------------------- analysis

NEEDS = {   # factor -> (what it means, player stat that addresses it, higher is better)
    "off_efg": ("shooting", "ts_pct", True),
    "off_3p": ("three-point shooting", "fg3_pct", True),
    "off_tov_pct": ("ball security", "tov36", False),
    "off_orb_pct": ("offensive rebounding", "oreb36", True),
    "off_ft_rate": ("getting to the line", "fta36", True),
    "def_efg": ("defense", "dbpm", True),
    "def_tov_pct": ("forcing turnovers", "stl36", True),
    "def_orb_pct": ("defensive rebounding", "dreb36", True),
}
STAT_WORDS = {"ts_pct": ("true shooting", "pct"), "fg3_pct": ("three-point %", "pct"),
              "tov36": ("turnovers per 36", "f1"), "oreb36": ("offensive rebounds per 36", "f1"),
              "fta36": ("free-throw attempts per 36", "f1"), "dbpm": ("defensive BPM", "sign"),
              "stl36": ("steals per 36", "f1"), "dreb36": ("defensive rebounds per 36", "f1")}


def _fmt(v, kind):
    if v is None or v != v:
        return "–"
    if kind == "sign" and abs(v) < 0.05:
        v = 0.0
    return f"{v:.1%}" if kind == "pct" else (f"{v:+.1f}" if v else "0.0") if kind == "sign" else f"{v:.1f}"


def player_rows(conn, names):
    """Per player: team, age, position, this season's line and rates, and
    value (BPM, VORP, WS/48 blended over this season and last by minutes)."""
    from engine import advanced as A
    ls = pd.read_sql("SELECT * FROM league_stats", conn)
    adv = pd.read_sql("SELECT * FROM advanced", conn)
    prev = f"{int(CURRENT_SEASON[:4]) - 1}-{CURRENT_SEASON[2:4]}"
    rows = []
    for n in names:
        k = A.key(n)
        r = ls[ls["player_name"].map(A.key) == k]
        a = adv[adv["key"] == k]
        now, last = a[a["season"] == CURRENT_SEASON], a[a["season"] == prev]
        row = {"player": n}
        if len(r):
            r = r.iloc[0]
            gp, mins = max(1, r["gp"]), max(1.0, r["min"])
            row.update(team=r["team_abbreviation"], age=int(r["age"]), gp=int(r["gp"]),
                       mpg=round(r["min"] / gp, 1), ppg=round(r["pts"] / gp, 1),
                       rpg=round(r["reb"] / gp, 1), apg=round(r["ast"] / gp, 1),
                       ts_pct=r["pts"] / (2 * (r["fga"] + 0.44 * r["fta"])) if r["fga"] + r["fta"] else None,
                       fg3_pct=r["fg3_pct"] if r["fg3a"] >= 10 else None,
                       fg3a36=r["fg3a"] * 36 / mins, tov36=r["tov"] * 36 / mins,
                       oreb36=r["oreb"] * 36 / mins, dreb36=r["dreb"] * 36 / mins,
                       fta36=r["fta"] * 36 / mins, stl36=r["stl"] * 36 / mins, minutes=float(r["min"]))
        both = pd.concat([now, last])
        if len(both) and both["mp"].sum() > 0:
            w = both["mp"]
            row.update(pos=(now["pos"].iloc[0] if len(now) else last["pos"].iloc[0]),
                       bpm=float((both["bpm"] * w).sum() / w.sum()),
                       dbpm=float((both["dbpm"] * w).sum() / w.sum()),
                       ws48=float((both["ws_48"] * w).sum() / w.sum()),
                       vorp=float(both["vorp"].sum()), blend_min=float(w.sum()))
        rows.append(row)
    return rows


def team_needs(conn, team, limit=3):
    """The team's weakest spots this season: [(factor, label, rank)] worst first."""
    from engine import preview as PV
    prof = PV.team_profiles(conn)
    if team not in prof.index:
        return []
    p = prof.loc[team]
    ranks = {k: int(p[f"{k}_rank"]) for k in NEEDS if k != "off_3p" and f"{k}_rank" in p}
    # three-point shooting from the box scores
    g = pd.read_sql("SELECT matchup, fg3m, fg3a FROM games WHERE season_id = ?", conn,
                    params=[f"2{CURRENT_SEASON[:4]}"])
    g["team"] = g["matchup"].str[:3]
    t3 = g.groupby("team")[["fg3m", "fg3a"]].sum()
    t3["pct"] = t3["fg3m"] / t3["fg3a"]
    if team in t3.index:
        ranks["off_3p"] = int(t3["pct"].rank(ascending=False, method="min")[team])
    worst = sorted(ranks.items(), key=lambda kv: -kv[1])[:limit]
    return [(k, NEEDS[k][0], r) for k, r in worst if r >= 18]


def _side_value(rows, stat):
    """Minutes-weighted average of a stat over players who have it."""
    vals = [(r.get(stat), r.get("minutes", 0)) for r in rows if r.get(stat) is not None and r.get(stat) == r.get(stat)]
    vals = [(v, m) for v, m in vals if m > 0]
    if not vals:
        return None
    return sum(v * m for v, m in vals) / sum(m for _, m in vals)


def analyze(conn, deal):
    """{"answer", "analysis", "table", "chart"} for a deal with any number of teams."""
    from engine import champions
    from engine.handlers import _and
    names = champions.team_names(conn)
    name = lambda t: champions.team_name(names, t, CURRENT_SEASON).split()[-1]
    teams = deal["teams"]
    everyone = player_rows(conn, [m["player"] for m in deal["moves"]])
    row = {r["player"]: r for r in everyone}
    gets = {t: [row[m["player"]] for m in deal["moves"] if m["to"] == t] for t in teams}
    gives = {t: [row[m["player"]] for m in deal["moves"] if m.get("from") == t] for t in teams}
    picks = {t: [p["what"] for p in deal["picks"] if p["to"] == t] for t in teams}

    def total(rows, key):
        return sum(r.get(key, 0) or 0 for r in rows)
    rated = [(r, t) for t in teams for r in gets[t] if r.get("bpm") is not None and (r.get("blend_min") or 0) >= 300]
    star = max(rated, key=lambda x: x[0]["bpm"]) if rated else None
    lines, blurbs = [], []
    for t in teams:
        bits = []
        mi, mo = total(gets[t], "mpg"), total(gives[t], "mpg")
        if mi > mo + 10:
            bits.append(f"{mi:.0f} minutes a game for {mo:.0f}")
        vi, vo = total(gets[t], "vorp"), total(gives[t], "vorp")
        if vi > vo + 0.3:
            bits.append(f"{vi:+.1f} VORP for {vo:+.1f}")
        if picks[t]:
            bits.append(f"{len(picks[t])} draft pick{'s' if len(picks[t]) != 1 else ''}")
        if bits:
            lines.append(f"The {name(t)} get {_and(bits)}.")
        blurbs.append(f"the {name(t)} get " + (", ".join(r["player"] for r in gets[t])
                                               or ("draft picks" if picks[t] else "nothing named yet")))
    answer = (f"The {name(star[1])} get the best player in the deal, {star[0]['player']}." if star else
              "; ".join(blurbs)[0].upper() + "; ".join(blurbs)[1:] + ".")
    parts = lines
    if len(teams) == 2:
        a, b = teams
        def main(rows):
            played = [r for r in rows if r.get("mpg")]
            return max(played, key=lambda r: r["mpg"]) if played else None
        pa, pb = main(gives[a]), main(gets[a])
        if pa and pb:
            f = lambda x, k, kind="f1": _fmt(x.get(k), kind)
            line = (f"Straight up, {pa['player']} for {pb['player']}: {f(pa, 'ppg')} vs {f(pb, 'ppg')} points, "
                    f"{f(pa, 'rpg')} vs {f(pb, 'rpg')} rebounds, {f(pa, 'ts_pct', 'pct')} vs {f(pb, 'ts_pct', 'pct')} true shooting")
            if pa.get("bpm") is not None and pb.get("bpm") is not None:
                edge = (f"edge to {pa['player']}" if pa["bpm"] > pb["bpm"] + 0.5 else
                        f"edge to {pb['player']}" if pb["bpm"] > pa["bpm"] + 0.5 else "about even")
                line += f", {pa['bpm']:+.1f} vs {pb['bpm']:+.1f} BPM, {edge}"
            parts.append(line + ".")
    if deal.get("conflicts"):
        parts.append("Reports disagree on " + ", ".join(deal["conflicts"]) + ", so they're left out until it's clear.")
    from engine import team_profile as TP
    factors = TP.game_factors(conn)
    panels = []
    for t in teams:
        needs = []
        rep = TP.team_report(conn, t, factors)
        for k, label, rank in team_needs(conn, t):
            stat, up = NEEDS[k][1], NEEDS[k][2]
            vin, vout = _side_value(gets[t], stat), _side_value(gives[t], stat)
            if vin is None or vout is None:
                continue
            word, kind = STAT_WORDS[stat]
            bt = TP.battle(rep, TP.FACTOR_BATTLE.get(k))
            cost = None
            if bt and sum(bt["lost"]) >= 3:
                (w, l) = bt["lost"]
                cost = f"{w}-{l} when they lose the {bt['label']} battle"
            needs.append({"label": label, "rank": _ordinal(rank), "stat": word, "in": _fmt(vin, kind),
                          "out": _fmt(vout, kind), "helps": bool((vin > vout) if up else (vin < vout)),
                          "cost": cost})
        card = lambda r: {"player": r["player"], "line": f"{r.get('ppg', '–')} / {r.get('rpg', '–')} / {r.get('apg', '–')}",
                          "mpg": r.get("mpg"), "bpm": None if r.get("bpm") is None else round(r["bpm"], 1)}
        panels.append({"team": t, "name": champions.team_name(names, t, CURRENT_SEASON), "logo": f"/img/teams/{t}.svg",
                       "gets": [card(r) for r in gets[t]], "gives": [card(r) for r in gives[t]],
                       "picks": picks[t], "needs": needs})
    table = [{"to": name(m["to"]), "player": m["player"], "from": name(m["from"]) if m.get("from") else "",
              "age": row[m["player"]].get("age"), "pos": row[m["player"]].get("pos"),
              "mpg": row[m["player"]].get("mpg"), "ppg": row[m["player"]].get("ppg"),
              "rpg": row[m["player"]].get("rpg"), "apg": row[m["player"]].get("apg"),
              "ts_pct": None if row[m["player"]].get("ts_pct") is None else round(float(row[m["player"]]["ts_pct"]), 3),
              "bpm": None if row[m["player"]].get("bpm") is None else round(row[m["player"]]["bpm"], 1),
              "vorp": None if row[m["player"]].get("vorp") is None else round(row[m["player"]]["vorp"], 1)}
             for m in deal["moves"]]
    chart = {"type": "trade", "teams": panels, "sources": len(deal.get("sources", [])),
             "note": f"Read from {len(deal.get('sources', []))} report{'s' if len(deal.get('sources', [])) != 1 else ''}. "
                     "Value is Basketball-Reference's BPM over this season and last; picks aren't valued. "
                     "Weak spots: this season's bottom-12 ranks in the four factors and three-point shooting."}
    return {"answer": answer, "analysis": " ".join(parts), "table": pd.DataFrame(table), "chart": chart}


def _ordinal(n):
    n = int(n)
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"
