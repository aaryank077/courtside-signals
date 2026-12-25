"""Game previews: four factors, mismatches and player head-to-heads
(engine/preview.py), on a small synthetic database.

    venv/bin/python tests/test_preview.py
"""

import os
import sqlite3
import sys
from pathlib import Path

import pandas as pd

os.environ["COURTSIDE_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import preview as P  # noqa: E402
from engine.vocab import CURRENT_SEASON  # noqa: E402

SID = f"2{CURRENT_SEASON[:4]}"


def _db():
    """30 teams; team T00 shoots far better than everyone, T29 defends worst."""
    rows = []
    teams = [f"T{i:02d}" for i in range(30)]
    gid = 0
    for i, a in enumerate(teams):
        for b in teams[i + 1:i + 4]:
            gid += 1
            for team, opp in ((a, b), (b, a)):
                good = team == "T00"
                leaky = opp == "T29"
                fgm = 50 if good or leaky else 40
                rows.append({"game_id": str(gid), "player_id": hash(team) % 10**6, "player_name": team,
                             "season_id": SID, "game_date": "2026-11-01", "matchup": f"{team} vs. {opp}",
                             "wl": "W" if good else "L", "min": 240, "fgm": fgm, "fga": 90, "fg3m": 12,
                             "fg3a": 35, "ftm": 15, "fta": 20, "oreb": 10, "dreb": 33, "reb": 43,
                             "ast": 25, "stl": 7, "blk": 5, "tov": 14, "pf": 20, "pts": 2 * fgm + 12 + 15})
    conn = sqlite3.connect(":memory:")
    pd.DataFrame(rows).to_sql("games", conn, index=False)
    return conn


def test_profiles_and_mismatch():
    conn = _db()
    prof = P.team_profiles(conn)
    assert len(prof) == 30
    assert prof.loc["T00", "off_efg_rank"] == 1
    assert prof.loc["T00", "off_efg"] > prof.loc["T05", "off_efg"]
    assert prof.loc["T29", "def_efg_rank"] == 30          # allows the best shooting
    found = P.key_factors(prof, "T00", "T29")
    assert found and found[0][0] == "T00" and found[0][2] == "efg", found


def test_player_vs_player():
    conn = sqlite3.connect(":memory:")
    games = pd.DataFrame([
        {"game_id": "1", "game_date": "2026-01-01", "player_id": 1, "matchup": "AAA vs. BBB", "wl": "W", "pts": 30, "reb": 5, "ast": 5},
        {"game_id": "1", "game_date": "2026-01-01", "player_id": 2, "matchup": "BBB @ AAA", "wl": "L", "pts": 20, "reb": 9, "ast": 2},
        {"game_id": "2", "game_date": "2026-02-01", "player_id": 1, "matchup": "AAA vs. CCC", "wl": "W", "pts": 25, "reb": 5, "ast": 5},
        # teammates in game 3: not a head-to-head
        {"game_id": "3", "game_date": "2026-03-01", "player_id": 1, "matchup": "AAA vs. DDD", "wl": "L", "pts": 10, "reb": 5, "ast": 5},
        {"game_id": "3", "game_date": "2026-03-01", "player_id": 2, "matchup": "AAA vs. DDD", "wl": "L", "pts": 12, "reb": 5, "ast": 5},
    ])
    games.to_sql("games", conn, index=False)
    reg, po = P.player_vs_player(conn, 1, 2)
    assert len(reg) == 1 and reg.iloc[0]["pts_a"] == 30 and reg.iloc[0]["wl_a"] == "W"
    assert po.empty


def test_live_parse():
    from engine import live
    payload = {"events": [{"date": "2026-12-17T01:00Z",
                           "status": {"period": 4, "displayClock": "7:45",
                                      "type": {"state": "in", "shortDetail": "7:45 - 4th"}},
                           "competitions": [{"competitors": [
                               {"homeAway": "home", "score": "109", "team": {"abbreviation": "CHI"}},
                               {"homeAway": "away", "score": "76", "team": {"abbreviation": "UTAH"}}]}]}]}
    g = live.parse(payload)[0]
    assert g["key"] == "UTA@CHI"             # ESPN's UTAH -> NBA.com's UTA
    assert (g["away_score"], g["home_score"], g["state"]) == (76, 109, "in")


def test_live_scores_stay_fresh():
    from datetime import datetime
    from engine import live
    now = datetime.fromisoformat("2026-12-25T16:00:00+00:00").timestamp()
    g = lambda state, start: {"state": state, "start": start}
    later, soon = g("pre", "2026-12-25T22:00Z"), g("pre", "2026-12-25T16:02Z")
    assert live.keep_for([later, g("in", "2026-12-25T15:00Z")], now) == live.LIVE_TTL
    assert live.keep_for([later], now) == live.IDLE_TTL
    assert live.keep_for([later, soon], now) == 120                               # not past the tip-off
    assert live.keep_for([g("pre", "2026-12-25T15:58Z")], now) == live.DUE_TTL    # due, not started
    assert live.keep_for([g("pre", "2026-12-25T10:00Z")], now) == live.IDLE_TTL   # postponed
    assert live.keep_for([], now) == live.keep_for([g("post", "2026-12-25T10:00Z"), g("pre", "TBD")], now) == live.IDLE_TTL


def test_stars():
    players = pd.DataFrame([
        {"player_id": 1, "player_name": "Scoring Rookie", "ppg": 25.7},
        {"player_id": 2, "player_name": "Role Player", "ppg": 21.0},
        {"player_id": 3, "player_name": "Old All-Star", "ppg": 14.0},
        {"player_id": 4, "player_name": "MVP Center", "ppg": 24.1},
        {"player_id": 5, "player_name": "Hot Guard", "ppg": 25.6},
    ])
    players.loc[len(players)] = {"player_id": 6, "player_name": "Faded All-NBA", "ppg": 12.0}
    honors = {3: {"recent": True, "all_nba": 0}, 4: {"recent": True, "all_nba": 8},
              5: {"recent": True, "all_nba": 1}, 6: {"recent": False, "all_nba": 4}}
    s = P.stars(players, honors)
    assert 2 not in set(s["player_id"])                       # 21 a game, no honors
    assert 6 not in set(s["player_id"])                       # his honors have expired
    assert {1, 3, 4, 5} == set(s["player_id"])                # 24+ a game, or recent honors
    assert s.iloc[0]["player_id"] == 4                        # All-NBA résumé outranks a hot guard


def test_sunset():
    conn = sqlite3.connect(":memory:")
    y = int(CURRENT_SEASON[:4])
    label = lambda back: f"{y - back}-{str(y - back + 1)[-2:]}"
    pd.DataFrame([
        {"player_id": 1, "award": "all_star", "season": label(1)},   # two recent All-Star picks
        {"player_id": 1, "award": "all_star", "season": label(2)},
        {"player_id": 2, "award": "all_star", "season": label(1)},   # one isn't enough
        {"player_id": 4, "award": "mvp", "season": label(6)},        # MVP lasts 6 seasons
    ]).to_sql("player_awards", conn, index=False)
    pd.DataFrame([
        {"player_id": 3, "team": "3rd", "season": label(4)},         # 3rd team: 3 seasons, expired
        {"player_id": 5, "team": "1st", "season": label(5)},         # 1st team: 5 seasons, still on
    ]).to_sql("all_nba", conn, index=False)
    h = P.honors_count(conn)
    assert h[1]["recent"] and not h[2]["recent"]
    assert not h[3]["recent"] and h[4]["recent"] and h[5]["recent"]


def test_trade_parse():
    from engine import trades as T
    d = T.parse("[Charania] BREAKING: The Denver Nuggets are trading Aaron Gordon, Zeke Nnaji, a 2031 "
                "first-round pick via Cleveland and one second-round pick to the Los Angeles Clippers for "
                "Rui Hachimura, Derrick Jones Jr. and Kris Dunn, sources tell ESPN.")
    assert d["teams"] == ["DEN", "LAC"]
    moves = {m["player"]: (m["from"], m["to"]) for m in d["moves"]}
    assert moves["Aaron Gordon"] == ("DEN", "LAC") and moves["Kris Dunn"] == ("LAC", "DEN")
    assert len(d["moves"]) == 5 and len(d["picks"]) == 2 and all(p["to"] == "LAC" for p in d["picks"])
    # a misread with nothing on one side is rejected
    assert T.parse("Clippers trade former Laker to Nuggets in blockbuster deal for Aaron Gordon, picks") is None


def test_trade_merge():
    from engine import trades as T
    full = T._deal(["DEN", "LAC"], [{"player": "A", "from": "DEN", "to": "LAC"},
                                    {"player": "B", "from": "LAC", "to": "DEN"}],
                   [{"what": "a 2031 first-round pick", "to": "LAC"}], "report one")
    more = T._deal(["DEN", "LAC"], [{"player": "B", "from": "LAC", "to": "DEN"},
                                    {"player": "C", "from": "LAC", "to": "DEN"}],
                   [{"what": "2031 first round pick", "to": "LAC"}, {"what": "a second-round pick", "to": "LAC"}],
                   "report two")
    assert T.same_deal(full, more)
    m = T.merge(full, more)
    assert {x["player"] for x in m["moves"]} == {"A", "B", "C"}          # union of players
    assert len(m["picks"]) == 2                                        # the same first isn't doubled
    assert len(m["sources"]) == 2
    clash = T._deal(["DEN", "LAC"], [{"player": "A", "from": "LAC", "to": "DEN"}], [], "report three")
    m2 = T.merge(m, clash)
    assert "A" in m2["conflicts"] and "A" not in {x["player"] for x in m2["moves"]}


def test_multi_team_and_headlines():
    from engine import trades as T
    from engine.discourse import short_headline
    d = T.parse("In a four-team deal, the Lakers are sending Austin Reaves to the Kings, the Kings are "
                "sending Zach LaVine to the Nuggets, the Nuggets are sending Jamal Murray to the Lakers and "
                "the Clippers are sending Kris Dunn to the Kings.")
    assert d and set(d["teams"]) == {"LAL", "SAC", "DEN", "LAC"} and len(d["moves"]) == 4
    d = T.parse("Lakers, Kings, Nuggets agree to three-team trade sending Austin Reaves to Sacramento, "
                "Jamal Murray to Los Angeles and Zach LaVine to Denver")
    assert d and {m["player"]: m["to"] for m in d["moves"]}["Jamal Murray"] == "LAL"
    assert short_headline("Bulls' Caleb Wilson uncertain of return date from hand injury but 'feels great'") \
        == "Bulls' Caleb Wilson uncertain of return date from hand injury"
    assert short_headline("Sources: Nuggets trading Gordon to Clippers for Hachimura, Jones, Dunn") \
        == "Nuggets trading Gordon to Clippers for Hachimura, Jones, Dunn"
    assert len(short_headline("James Harden has 26 points, Evan Mobley adds 24 to lead weary Cavaliers in "
                              "130-112 win over Magic")) <= 72


def test_team_profile():
    from engine import team_profile as TP
    conn = _db()
    d = TP.game_factors(conn)
    t0 = d[d["team"] == "T00"]
    # T00 out-shoots everyone and wins every game it plays here
    assert t0["won_efg"].all() and t0["win"].all()
    lg = TP.league_battles(d)
    assert set(lg) == set(TP.BATTLES)


def test_deciding_factor():
    """The edge to watch is a mismatch that decides games: a huge turnover gap
    that doesn't move AAA's record loses to a smaller shooting gap that does."""
    import pandas as pd
    from engine import preview as PV
    ranks = {"AAA": {"off_efg_rank": 8, "off_tov_pct_rank": 1, "off_orb_pct_rank": 15, "off_ft_rate_rank": 15,
                     "def_efg_rank": 15, "def_tov_pct_rank": 15, "def_orb_pct_rank": 15, "def_ft_rate_rank": 15},
             "BBB": {"off_efg_rank": 15, "off_tov_pct_rank": 15, "off_orb_pct_rank": 15, "off_ft_rate_rank": 15,
                     "def_efg_rank": 18, "def_tov_pct_rank": 30, "def_orb_pct_rank": 15, "def_ft_rate_rank": 15}}
    prof = pd.DataFrame(ranks).T
    rows = []
    for i in range(20):
        win = i % 2 == 0
        for team in ("AAA", "BBB"):
            w = win if team == "AAA" else not win
            # shooting decides every game; turnovers are a coin flip
            rows.append({"team": team, "win": w, "won_efg": w, "won_tov": i % 4 < 2,
                         "won_orb": i % 3 == 0, "won_ftr": i % 5 < 2, "won_fg3": w})
    d = pd.DataFrame(rows)
    pick = PV.deciding_factor(None, prof, "AAA", "BBB", d)
    assert pick["off"] == "AAA" and pick["k"] == "efg", pick


def test_headline_checks():
    """A team's numbers aren't a player's line; impossible stats are dropped;
    injury and feature headlines get the question that fits the story."""
    from engine import headlines as HL
    f = HL.frame_with_rules("Hornets hit 23 3-pointers to beat Thunder 121-109 for 4th straight win",
                            "Kon Knueppel had 28 points and 13 rebounds.")
    assert f["kind"] == "team_streak" and not any(f["stat_line"].values()), f
    assert HL.plausible({"pts": 30, "fg3m": 23})["fg3m"] == 0
    f = HL.frame_with_rules("Pacers' Tyrese Haliburton to miss extended time with hamstring strain", "")
    assert [q for q, _ in HL.questions(f)][0] == "Tyrese Haliburton injury history", HL.questions(f)
    f = HL.frame_with_rules("Why Luka Doncic's dominance is historic -- but dangerous", "")
    assert [q for q, _ in HL.questions(f)][0] == "Luka Dončić usage and turnovers", HL.questions(f)


if __name__ == "__main__":
    failed = 0
    for test in (test_profiles_and_mismatch, test_player_vs_player, test_live_parse, test_stars, test_sunset, test_trade_parse, test_trade_merge, test_multi_team_and_headlines, test_team_profile, test_deciding_factor, test_headline_checks):
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {test.__name__}: {e!r}")
    sys.exit(1 if failed else 0)
