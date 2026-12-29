"""Who is hurt now, and until when: ESPN's injury report, read once a day.

A box score shows that a player is missing, not whether he's coming back. The
report gives an expected return date, which is what the power rankings need
(engine/power.py): only someone due back after the playoffs start changes a
team's number.

    injury_report(player, status, returns, part, updated)
"""

import pandas as pd

from engine.advanced import key

URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
PLAYOFFS = "04-15"      # about when they start
STALE = 7               # days a stored report is trusted if ESPN can't be reached


def parse(payload):
    """[{player, status, returns, part}], from ESPN's report."""
    out = []
    for team in payload.get("injuries") or []:
        for x in team.get("injuries") or []:
            name, d = (x.get("athlete") or {}).get("displayName"), x.get("details") or {}
            if name:
                out.append({"player": name, "status": x.get("status") or "", "returns": (d.get("returnDate") or "")[:10], "part": d.get("type") or ""})
    return out


def update(conn, today=None):
    """Replace the stored report with today's. An empty answer keeps the old one."""
    from engine.boxscores import _get
    from engine.fetch import no_network
    if no_network():
        return 0
    rows = parse(_get(URL))
    if rows:
        now = today or pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")
        pd.DataFrame(rows).assign(updated=now).to_sql("injury_report", conn, if_exists="replace", index=False)
    return len(rows)


def _phrase(part):
    p = part.lower()
    if not p or "not injury" in p or p in ("rest", "personal", "suspension", "undisclosed", "other"):
        return ""
    return " with an illness" if p == "illness" else f" with {'an' if p[0] in 'aeiou' else 'a'} {p}{'' if p == 'concussion' else ' injury'}"


def standing(conn, name, on):
    """A player's place on the stored report as of day `on`: "is out with a knee
    injury, expected back around Dec 30". "" when he isn't on it, None when
    there's no report recent enough to say."""
    try:
        rows = conn.execute("SELECT player, status, returns, part, updated FROM injury_report").fetchall()
    except Exception:
        return None
    on = pd.Timestamp(on)
    if not rows or (on - pd.Timestamp(rows[0][4])).days > STALE:
        return None
    for player, status, returns, part, _ in rows:
        if key(player) != key(name):
            continue
        if status != "Out":
            return "is day-to-day" + _phrase(part) if status == "Day-To-Day" else ""
        back = pd.Timestamp(returns) if returns else None
        end = pd.Timestamp(year=on.year + (on.month >= 9), month=7, day=1)
        when = "" if back is None or back < on else " for the season" if back >= end else f", expected back around {back.strftime('%b')} {back.day}"
        return f"is out{when}{_phrase(part)}" if when == " for the season" else f"is out{_phrase(part)}{when}"
    return ""


def out_for_playoffs(conn, year, on):
    """Names (as advanced.key) not due back before the playoffs of the season
    that started in `year`. `on`: the day being ranked, to ignore an old report."""
    try:
        rows = conn.execute("SELECT player, status, returns, updated FROM injury_report").fetchall()
    except Exception:
        return set()
    return {key(p) for p, status, returns, updated in rows
            if status == "Out" and returns >= f"{year + 1}-{PLAYOFFS}" and (pd.Timestamp(on) - pd.Timestamp(updated)).days <= STALE}
