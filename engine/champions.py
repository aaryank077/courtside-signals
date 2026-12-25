"""NBA champions by season, and which players won them.

The champion is the team that won each season's last playoff game. Seasons
come from the Kaggle NBA Database's game.csv (Wyatt Walsh; archive.zip in the
project folder) where it has them, and from nba_api's LeagueGameLog (playoffs,
one call per season) for the seasons it lacks, so the list is read from game
results rather than typed in. Stored in `champions(season, team, final_date)`.

A player won a title when his last regular-season team that season was the
champion (a mid-season trade counts for the team he finished with). That counts
the whole roster, including players hurt for the playoffs, as rings usually are.

    venv/bin/python seed.py --champions            # uses archive.zip if present

team_names(): what each team was called each season ("CHA" in 2011-12 is the
Charlotte Bobcats), also from game.csv, for team-record answers.

The server's daily refresh calls build() too: nothing to fetch most days, one
call a day in June until this season's champion is in.
"""

import io
import time
import zipfile
from pathlib import Path

import pandas as pd

from engine.fetch import offline, with_retries
from engine.vocab import CURRENT_SEASON

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "archive.zip"
FIRST_YEAR = 1946


def _label(year):
    return f"{year}-{str(year + 1)[-2:]}"


def finished_seasons():
    """Seasons whose Finals are over: every season before the current one."""
    return [_label(y) for y in range(FIRST_YEAR, int(CURRENT_SEASON[:4]))]


def _last_games(df):
    """Rows: one per season, the winner of its last playoff game."""
    df = df.sort_values(["game_date", "game_id"])
    last = df.groupby("season").tail(1)
    return last


def from_archive(path=ARCHIVE):
    """{season: (team, final_date)} from game.csv in the Kaggle archive."""
    if not path or not Path(path).exists():
        return {}
    with zipfile.ZipFile(path) as z:
        with z.open("csv/game.csv") as f:
            df = pd.read_csv(io.TextIOWrapper(f, encoding="utf-8"),
                             usecols=["season_id", "game_id", "game_date", "wl_home",
                                      "team_abbreviation_home", "team_abbreviation_away",
                                      "season_type"])
    df = df[df["season_type"] == "Playoffs"].copy()
    df["season"] = (df["season_id"] % 10000).map(_label)
    df["game_date"] = pd.to_datetime(df["game_date"]).dt.strftime("%Y-%m-%d")
    out = {}
    for r in _last_games(df).itertuples():
        team = r.team_abbreviation_home if r.wl_home == "W" else r.team_abbreviation_away
        out[r.season] = (team, r.game_date)
    return out


def from_nba_api(season, require_wins=None):
    """(team, final_date) for one season from its playoff team game log, or None.
    require_wins: only accept a winner with this many playoff wins (16 since
    2003), so a season still in its Finals isn't read as finished."""
    from nba_api.stats.endpoints import leaguegamelog
    df = with_retries(lambda: leaguegamelog.LeagueGameLog(
        season=season, player_or_team_abbreviation="T",
        season_type_all_star="Playoffs", timeout=60).get_data_frames()[0],
        f"{season} playoffs")
    if df is None or df.empty:
        return None
    df = df.rename(columns=str.lower)
    df["game_date"] = pd.to_datetime(df["game_date"]).dt.strftime("%Y-%m-%d")
    last = df[df["game_id"] == df.sort_values(["game_date", "game_id"])["game_id"].iloc[-1]]
    won = last[last["wl"] == "W"]
    if won.empty:
        return None
    team = won["team_abbreviation"].iloc[0]
    if require_wins and ((df["team_abbreviation"] == team) & (df["wl"] == "W")).sum() < require_wins:
        return None
    return team, won["game_date"].iloc[0]


def build(conn, archive=ARCHIVE, pause=1.0, say=print, current_only=False):
    """Fill the champions table: archive first, nba_api for the gaps.
    current_only (the server's daily refresh): just this season's champion,
    never the past-season backfill, which is seed.py's job."""
    conn.execute("CREATE TABLE IF NOT EXISTS champions "
                 "(season TEXT PRIMARY KEY, team TEXT, final_date TEXT)")
    have = {r[0] for r in conn.execute("SELECT season FROM champions")}
    found = {} if current_only else {s: v for s, v in from_archive(archive).items()
                                         if s not in have}
    for season in ([] if current_only else finished_seasons()):
        if season in have or season in found:
            continue
        got = from_nba_api(season)
        if got:
            found[season] = got
        else:
            say(f"  no playoff results for {season}")
        time.sleep(pause)
    # this season, once June comes: stored as soon as someone has 16 playoff wins
    from datetime import date
    today = date.today()
    end_year = int(CURRENT_SEASON[:4]) + 1
    if CURRENT_SEASON not in have and not offline() and (today.year, today.month) >= (end_year, 6):
        got = from_nba_api(CURRENT_SEASON, require_wins=16)
        if got:
            found[CURRENT_SEASON] = got
    conn.executemany("INSERT OR REPLACE INTO champions VALUES (?, ?, ?)",
                     [(s, t, d) for s, (t, d) in found.items()])
    conn.commit()
    return len(found)


def team_names(conn, archive=ARCHIVE):
    """{(abbreviation, season): name} as the team was called that season, from
    game.csv ("CHA" in 2011-12 is the Charlotte Bobcats). Stored in team_names
    on first use; empty when neither the table nor the archive is there."""
    try:
        rows = conn.execute("SELECT team, season, name FROM team_names").fetchall()
    except Exception:
        rows = []
    if not rows and archive and Path(archive).exists():
        with zipfile.ZipFile(archive) as z:
            with z.open("csv/game.csv") as f:
                df = pd.read_csv(io.TextIOWrapper(f, encoding="utf-8"),
                                 usecols=["season_id", "team_abbreviation_home", "team_name_home",
                                          "team_abbreviation_away", "team_name_away", "season_type"])
        df = df[df["season_type"] == "Regular Season"]
        df["season"] = (df["season_id"] % 10000).map(_label)
        pairs = pd.concat([
            df[["team_abbreviation_home", "season", "team_name_home"]].set_axis(["team", "season", "name"], axis=1),
            df[["team_abbreviation_away", "season", "team_name_away"]].set_axis(["team", "season", "name"], axis=1),
        ]).drop_duplicates(["team", "season"])
        conn.execute("CREATE TABLE IF NOT EXISTS team_names (team TEXT, season TEXT, name TEXT)")
        conn.executemany("INSERT INTO team_names VALUES (?, ?, ?)", pairs.itertuples(index=False))
        conn.commit()
        rows = list(pairs.itertuples(index=False))
    return {(t, s): n for t, s, n in rows}


def team_name(names, team, season):
    """The team's name that season; for a season the archive lacks, the latest
    name under that abbreviation; else the abbreviation itself."""
    if (team, season) in names:
        return names[(team, season)]
    later = sorted((s, n) for (t, s), n in names.items() if t == team)
    return later[-1][1] if later else team


def player_titles(conn, player_id):
    """DataFrame (season, team, final_date) of the titles a player won."""
    try:
        champs = pd.read_sql("SELECT * FROM champions", conn)
    except pd.errors.DatabaseError:
        return None
    games = pd.read_sql("SELECT season_id, game_date, matchup FROM games WHERE player_id = ?",
                        conn, params=[player_id])
    if games.empty or champs.empty:
        return champs.iloc[0:0]
    try:        # naming the format is many times faster than working each date out
        games["date"] = pd.to_datetime(games["game_date"], format="%b %d, %Y")
    except ValueError:
        games["date"] = pd.to_datetime(games["game_date"], format="mixed")
    last = games.sort_values("date").groupby("season_id").tail(1)
    last = last.assign(season=last["season_id"].map(lambda s: _label(int(str(s)[1:]))),
                       team=last["matchup"].str[:3])
    won = last.merge(champs, on=["season", "team"])
    return won[["season", "team", "final_date"]].sort_values("season").reset_index(drop=True)
