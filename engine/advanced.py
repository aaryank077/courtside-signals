"""Basketball-Reference advanced stats for every regular season: PER, true
shooting, usage, Win Shares (offensive, defensive, per 48), Box Plus/Minus
(offensive, defensive) and VORP.

Source: Sumitro Datta's "NBA Stats (1947-present)" on Kaggle, scraped from
Basketball-Reference (https://www.kaggle.com/datasets/sumitrodatta/nba-aba-baa-stats).
Download the zip into the project folder, then:

    venv/bin/python seed.py --advanced path/to/the.zip

Tables:
    advanced    one row per player-season (NBA and BAA; a traded player's
                combined row only), Basketball-Reference's numbers as published
    mvp_seasons (season, bref_id, player) MVP winners, from the award-voting
                file, plus NBA.com's award list for seasons it doesn't have yet

Not every stat goes back to 1946-47: Basketball-Reference has PER and Win
Shares from the start (estimated where the box score is thin) but BPM and
VORP only from 1973-74, when steals, blocks and turnovers began to be counted.
"""

import io
import re
import unicodedata
import zipfile

import pandas as pd

# our column -> the names the CSV has used for it
COLUMNS = {
    "season": ["season"], "league": ["lg"], "player": ["player"], "bref_id": ["player_id"],
    "age": ["age"], "team": ["team", "tm"], "pos": ["pos"], "g": ["g"], "mp": ["mp"],
    "per": ["per"], "ts_pct": ["ts_percent", "ts_pct"], "usg_pct": ["usg_percent", "usg_pct"],
    "ows": ["ows"], "dws": ["dws"], "ws": ["ws"], "ws_48": ["ws_48"],
    "obpm": ["obpm"], "dbpm": ["dbpm"], "bpm": ["bpm"], "vorp": ["vorp"],
}
STATS = ["per", "ts_pct", "usg_pct", "ows", "dws", "ws", "ws_48", "obpm", "dbpm", "bpm", "vorp"]
LABELS = {"per": "PER", "ts_pct": "true shooting", "usg_pct": "usage rate",
          "ows": "offensive Win Shares", "dws": "defensive Win Shares", "ws": "Win Shares",
          "ws_48": "Win Shares per 48 minutes", "obpm": "offensive Box Plus/Minus",
          "dbpm": "defensive Box Plus/Minus", "bpm": "Box Plus/Minus", "vorp": "VORP"}
# stats that add up over a career; the rest are rates
CUMULATIVE = {"ows", "dws", "ws", "vorp"}
FIRST_SEASON = {"bpm": "1973-74", "obpm": "1973-74", "dbpm": "1973-74", "vorp": "1973-74",
                "usg_pct": "1977-78"}


def key(name):
    """'Nikola Jokić' and 'Nikola Jokic' -> 'nikola jokic'; drops Jr./III."""
    name = unicodedata.normalize("NFKD", str(name))
    name = "".join(c for c in name if not unicodedata.combining(c)).lower()
    name = re.sub(r"[^a-z ]", "", name)
    return re.sub(r" (jr|sr|ii|iii|iv)$", "", name).strip()


def _csv(z, pattern):
    hit = next((n for n in z.namelist() if re.search(pattern, n, re.I)), None)
    if not hit:
        return None
    with z.open(hit) as f:
        return pd.read_csv(io.TextIOWrapper(f, encoding="utf-8"))


def _pick(df):
    out = pd.DataFrame()
    for ours, theirs in COLUMNS.items():
        col = next((c for c in theirs if c in df.columns), None)
        out[ours] = df[col] if col else None
    return out


def parse(df):
    """Advanced.csv -> our advanced table (NBA/BAA, one row per player-season)."""
    df = _pick(df)
    df = df[df["league"].isin(["NBA", "BAA"])].copy()
    # a traded player has a row per team plus a combined row ("TOT", or "2TM",
    # "3TM" in newer files): keep the combined one
    combined = df["team"].astype(str).str.match(r"^(TOT|\dTM)$")
    multi = df.duplicated(["season", "bref_id"], keep=False)
    df = df[~multi | combined]
    end = df["season"].astype(int)
    df["season"] = [f"{y - 1}-{str(y)[-2:]}" for y in end]
    for c in ["g", "mp", *STATS]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["key"] = df["player"].map(key)
    return df.reset_index(drop=True)


def mvps(shares):
    """Player Award Shares.csv -> (season, bref_id, player) for each NBA MVP."""
    if shares is None:
        return pd.DataFrame(columns=["season", "bref_id", "player"])
    s = shares
    award = s["award"].astype(str).str.lower()
    s = s[award.str.contains("mvp") & ~award.str.contains("aba") & s["winner"].astype(bool)]
    end = s["season"].astype(int)
    return pd.DataFrame({"season": [f"{y - 1}-{str(y)[-2:]}" for y in end],
                         "bref_id": s["player_id"].values, "player": s["player"].values})


def load(conn, path):
    """Read the Kaggle zip into the advanced and mvp_seasons tables."""
    with zipfile.ZipFile(path) as z:
        adv = _csv(z, r"(^|/)Advanced\.csv$")
        shares = _csv(z, r"Player Award Shares\.csv$")
        info = next((i for i in z.infolist() if i.filename.endswith("Advanced.csv")), None)
    # when the snapshot was taken: this season's numbers are as of then
    if info is not None:
        y, m, d = info.date_time[:3]
        conn.execute("CREATE TABLE IF NOT EXISTS refresh_log (key TEXT PRIMARY KEY, refreshed_on TEXT)")
        conn.execute("INSERT OR REPLACE INTO refresh_log VALUES (?, ?)",
                     ("advanced_asof", f"{y:04d}-{m:02d}-{d:02d}"))
    if adv is None:
        raise ValueError("No Advanced.csv in that zip.")
    df = parse(adv)
    df.to_sql("advanced", conn, if_exists="replace", index=False)
    conn.execute("CREATE INDEX IF NOT EXISTS advanced_key ON advanced (key, season)")
    winners = mvps(shares)
    # seasons the voting file doesn't have yet: NBA.com's award list (player_awards)
    try:
        nba = pd.read_sql("SELECT season, player_name FROM player_awards WHERE award = 'mvp'", conn)
    except Exception:
        nba = pd.DataFrame(columns=["season", "player_name"])
    ids = df.drop_duplicates(["season", "key"]).set_index(["season", "key"])["bref_id"]
    for r in nba[~nba["season"].isin(winners["season"])].itertuples():
        bref = ids.get((r.season, key(r.player_name)))
        if bref is not None:
            winners.loc[len(winners)] = [r.season, bref, r.player_name]
    winners.to_sql("mvp_seasons", conn, if_exists="replace", index=False)
    conn.commit()
    return len(df)


def qualified(df):
    """Seasons with enough minutes to rank: Basketball-Reference's rate-stat
    leaderboards ask for about 1,500 minutes in an 82-game season; scaled
    here by the season's length (the most games anyone played)."""
    longest = df.groupby("season")["g"].transform("max")
    return df[df["mp"] >= 1500 * longest / 82]
