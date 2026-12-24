"""This season's schedule and team logos.

- The schedule: nba_api's ScheduleLeagueV2, every game of the season in one
  call (dates, home and away, status, scores once played). Stored in the
  `schedule` table and refreshed at most once a day (refresh_log "schedule").
- Logos: each franchise's SVG from NBA.com's logo CDN, downloaded once into
  web/img/teams/<TRICODE>.svg (30 requests, ever). NBA logos are trademarks;
  they identify the teams here.

With COURTSIDE_OFFLINE=1 nothing is fetched; with COURTSIDE_NO_NBA=1 only the logos are.
"""

import time
import urllib.request
from datetime import date
from pathlib import Path

import pandas as pd

from engine.fetch import _last_refresh, _mark_refreshed, no_network, offline, with_retries
from engine.vocab import CURRENT_SEASON

ROOT = Path(__file__).resolve().parent.parent
LOGO_DIR = ROOT / "web" / "img" / "teams"
LOGO_URL = "https://cdn.nba.com/logos/nba/{team_id}/global/L/logo.svg"
COLUMNS = {"gameId": "game_id", "gameDateTimeUTC": "start_utc", "gameDateEst": "date_est",
           "gameStatus": "status", "gameStatusText": "status_text", "arenaName": "arena",
           "arenaCity": "city", "gameLabel": "label",
           "homeTeam_teamId": "home_id", "homeTeam_teamTricode": "home",
           "homeTeam_teamCity": "home_city", "homeTeam_teamName": "home_name",
           "homeTeam_score": "home_score",
           "awayTeam_teamId": "away_id", "awayTeam_teamTricode": "away",
           "awayTeam_teamCity": "away_city", "awayTeam_teamName": "away_name",
           "awayTeam_score": "away_score"}


def fetch(season=CURRENT_SEASON):
    """The season's schedule as a DataFrame, or None."""
    from nba_api.stats.endpoints import scheduleleaguev2
    frames = with_retries(lambda: scheduleleaguev2.ScheduleLeagueV2(
        season=season, timeout=30).get_data_frames(), f"{season} schedule")
    if not frames:
        return None
    return tidy(frames[0])


def tidy(df):
    """The schedule table's columns from ScheduleLeagueV2-style rows."""
    df = df[[c for c in COLUMNS if c in df.columns]].rename(columns=COLUMNS)
    # regular season and playoffs only (no preseason, All-Star or Cup exhibition)
    df = df[df["game_id"].astype(str).str[:3].isin(["002", "004", "006"])].copy()
    df["date_est"] = pd.to_datetime(df["date_est"]).dt.strftime("%Y-%m-%d")
    return df.reset_index(drop=True)


def ensure(conn):
    """Refresh the schedule table at most once a day; keep the old copy on failure."""
    if offline() or _last_refresh(conn, "schedule") == date.today().isoformat():
        return
    df = fetch()
    if df is None or df.empty:
        return
    df.to_sql("schedule", conn, if_exists="replace", index=False)
    _mark_refreshed(conn, "schedule")


def load(conn):
    ensure(conn)
    try:
        return pd.read_sql("SELECT * FROM schedule", conn)
    except pd.errors.DatabaseError:
        return pd.DataFrame()


def upcoming(conn, days=3, team=None, today=None):
    """Games not yet played in the next `days` days (from today, US Eastern
    dates), soonest first; optionally only one team's."""
    df = load(conn)
    if df.empty:
        return df
    today = today or pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")
    end = (pd.Timestamp(today) + pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    q = df[(df["status"] < 3) & (df["date_est"] >= today) & (df["date_est"] < end)]
    if team:
        q = q[(q["home"] == team) | (q["away"] == team)]
    return q.sort_values("start_utc").reset_index(drop=True)


def logos(conn=None, pause=0.3, say=print):
    """Download any missing franchise logos; returns how many were fetched."""
    from nba_api.stats.static import teams
    LOGO_DIR.mkdir(parents=True, exist_ok=True)
    got = 0
    for t in teams.get_teams():
        path = LOGO_DIR / f"{t['abbreviation']}.svg"
        if path.exists() or no_network():
            continue
        req = urllib.request.Request(LOGO_URL.format(team_id=t["id"]),
                                     headers={"User-Agent": "courtside-signals/0.1"})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = resp.read()
        except OSError as e:
            say(f"  logo for {t['abbreviation']} failed: {e}")
            continue
        if data.lstrip().startswith(b"<"):
            path.write_bytes(data)
            got += 1
        time.sleep(pause)
    return got
