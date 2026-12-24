"""Technical fouls, flagrant fouls and ejections this season, from ESPN.

nba_api's box scores only count personal fouls, so these come from ESPN's
public player stats (the same data as espn.com/nba/stats/player/_/stat/technical-fouls).
One request returns every player who has appeared this season; it's stored in
the `discipline` table and refreshed at most once a day (refresh_log key
"discipline"). With COURTSIDE_OFFLINE=1 nothing is fetched.
"""

import json
import re
import unicodedata
import urllib.request
from datetime import date

import pandas as pd

from engine.fetch import _last_refresh, _mark_refreshed, no_network
from engine.vocab import CURRENT_SEASON

URL = ("https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba/statistics/"
       "byathlete?region=us&lang=en&contentorigin=espn&isqualified=false&page=1"
       "&limit=1000&sort=general.technicalFouls:desc&season={season}&seasontype=2")
_USER_AGENT = "courtside-signals/0.1"

# ESPN's "general" category fields we keep, and our column names
FIELDS = {"gamesPlayed": "gp", "technicalFouls": "tech", "flagrantFouls": "flagrant",
          "ejections": "ejections", "fouls": "pf"}
LABELS = {"tech": "technical fouls", "flagrant": "flagrant fouls", "ejections": "ejections"}
# ESPN's abbreviations where they differ from nba_api's
TEAM_CODES = {"GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS"}
SINGULAR = {"tech": "technical foul", "flagrant": "flagrant foul", "ejections": "ejection"}


def _key(name):
    """"Luka Dončić" and "Luka Doncic" -> "luka doncic"; drops Jr./III."""
    name = unicodedata.normalize("NFKD", name)
    name = "".join(c for c in name if not unicodedata.combining(c)).lower()
    name = re.sub(r"[^a-z ]", "", name)
    return re.sub(r" (jr|sr|ii|iii|iv)$", "", name).strip()


def _roster_names():
    """A mapper from ESPN's spelling to nba_api's ("Luka Doncic" -> "Luka Dončić"),
    active players first, so answers show the same names and headshots."""
    from engine import roster
    names = {}
    for p in sorted(roster.get_players(), key=lambda p: not p["is_active"]):
        names.setdefault(_key(p["full_name"]), p["full_name"])
    return lambda n: names.get(_key(n), n)


def espn_season(season=CURRENT_SEASON):
    """"2026-27" -> 2027 (ESPN names a season by the year it ends)."""
    return int(season[:4]) + 1


def parse(payload, season=CURRENT_SEASON):
    """ESPN byathlete JSON -> DataFrame (player_name, team, gp, tech, flagrant,
    ejections, pf, season)."""
    names = next((c["names"] for c in payload.get("categories", [])
                  if c.get("name") == "general"), [])
    rows = []
    for a in payload.get("athletes", []):
        general = next((c for c in a.get("categories", []) if c.get("name") == "general"), None)
        if not general or not names:
            continue
        values = dict(zip(names, general.get("totals", [])))
        row = {"player_name": a["athlete"].get("displayName", ""),
               "team": TEAM_CODES.get(a["athlete"].get("teamShortName", ""),
                                      a["athlete"].get("teamShortName", ""))}
        for src, col in FIELDS.items():
            try:
                row[col] = int(float(values.get(src, 0) or 0))
            except ValueError:
                row[col] = 0
        rows.append(row)
    df = pd.DataFrame(rows, columns=["player_name", "team", *FIELDS.values()])
    df["player_name"] = df["player_name"].map(_roster_names())
    df["season"] = season
    return df


def ensure(conn):
    """Refresh the discipline table at most once a day; keep the old copy on failure."""
    if no_network() or _last_refresh(conn, "discipline") == date.today().isoformat():
        return
    try:
        req = urllib.request.Request(URL.format(season=espn_season()),
                                     headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=15) as resp:
            df = parse(json.load(resp))
    except (OSError, ValueError, KeyError):
        return
    if df.empty:
        return
    df.to_sql("discipline", conn, if_exists="replace", index=False)
    _mark_refreshed(conn, "discipline")


def load(conn):
    ensure(conn)
    try:
        return pd.read_sql("SELECT * FROM discipline", conn)
    except pd.errors.DatabaseError:
        return pd.DataFrame()
