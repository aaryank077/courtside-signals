"""Parser tests. Run from the repo root with either:

    venv/bin/python tests/test_parser.py
    venv/bin/python -m pytest tests        (if pytest is installed)

PARSE_CASES only need nba_api's built-in player list (no network). The
ANSWER_CASES also read courtside.db (run seed.py first) and are skipped if it
hasn't been seeded. Tests never call nba_api.
"""

import os
import re
import sys
from pathlib import Path

# answer from what's stored; never call nba_api during tests
os.environ["COURTSIDE_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import tempfile  # noqa: E402

from engine import handlers  # noqa: E402
from engine.parser import ask, parse, unread_words  # noqa: E402
from engine.vocab import CURRENT_SEASON  # noqa: E402

# keep test questions out of the real failed_queries.jsonl
handlers._FAILED_PATH = Path(tempfile.mkdtemp()) / "failed_queries.jsonl"

PARSE_CASES = [
    # his team without him: the opposite of his record with it
    ("Lakers record without Luka Doncic", "without", {"player": "Luka Dončić", "team": "LAL"}),
    ("How do the Lakers do without Luka?", "without", {"player": "Luka Dončić", "team": "LAL"}),
    ("How do expansion teams do in their first season?", "expansion", {}),
    ("lebron record against former teams", "former_teams", {"player": "LeBron James"}),
    ("How does Durant do vs his old teams?", "former_teams", {"player": "Kevin Durant"}),
    ("How do relocated teams do?", "expansion", {"kind": "relocated"}),
    ("How many Finals rematches have been played on Christmas?", "christmas", {}),
    ("Power rankings", "power_rankings", {}),
    ("Are the Celtics real contenders?", "power_rankings", {"team": "BOS"}),
    ("Will the Spurs win 60 games?", "season_wins", {"team": "SAS", "mark": 60}),
    ("how likely is it the celtics break 55 wins?", "season_wins", {"team": "BOS", "mark": 55}),
    ("How many games will the Lakers win?", "season_wins", {"team": "LAL"}),
    ("Luka clutch stats", "clutch", {"player": "Luka Dončić"}),
    ("Who's the most clutch player this season?", "clutch", {}),
    ("MVP race", "award_race", {"award": "mvp"}),
    ("Where does Luka rank in the DPOY race?", "award_race", {"award": "dpoy", "player": "Luka Dončić"}),
    ("Will a team win 74 games?", "projection", {"key": "team_wins74"}),
    ("How likely is a team without a Christmas game to win the title?", "christmas", {"kind": "odds"}),
    ("How many finalists didn't play on Christmas?", "christmas", {"kind": "finalists"}),
    ("What decided the 2016 Finals?", "series_recap", {"season": "2015-16"}),
    ("Knicks vs Spurs playoff recap", "series_recap", {"teams": ["NYK", "SAS"]}),
    # the five original questions
    ("Steph Curry's best 3-point shooting season with at least 400 attempts",
     "best_season", {"player": "Stephen Curry", "stat": "fg3_pct", "min": {"fg3a": 400}}),
    ("How many 30-point games does Luka have against the Lakers?",
     "game_count", {"player": "Luka Dončić", "conditions": {"pts": 30}, "opponent": "LAL"}),
    ("What are Jokić's rebound numbers against the Celtics?",
     "player_averages", {"player": "Nikola Jokić", "stats": ["reb"], "opponent": "BOS"}),
    ("Who leads the league in assists per game this season among players averaging 30+ minutes?",
     "league_leaders", {"stat": "ast", "min_minutes": 30, "season": "2026-27"}),
    # reworded and new questions
    ("Has Luka ever dropped 40 on the Clippers?",
     "game_count", {"player": "Luka Dončić", "conditions": {"pts": 40}, "opponent": "LAC"}),
    ("how many 30 pt games does luka doncic have vs LAL",
     "game_count", {"player": "Luka Dončić", "conditions": {"pts": 30}, "opponent": "LAL"}),
    ("How many triple-doubles does Jokic have this season?",
     "game_count", {"player": "Nikola Jokić", "conditions": {"pts": 10, "reb": 10, "ast": 10},
                    "season": "2026-27"}),
    ("How many games with 10+ assists and 10+ rebounds does Luka have on the road?",
     "game_count", {"player": "Luka Dončić", "conditions": {"ast": 10, "reb": 10},
                    "home_away": "away"}),
    ("Jokic worst free throw percentage season",
     "best_season", {"player": "Nikola Jokić", "stat": "ft_pct", "ascending": True}),
    ("What was Curry's best scoring season?",
     "best_season", {"player": "Stephen Curry", "stat": "pts"}),
    ("How many points does Curry average against Boston?",
     "player_averages", {"player": "Stephen Curry", "stats": ["pts"], "opponent": "BOS"}),
    ("Curry points at home in 2023-24",
     "player_averages", {"player": "Stephen Curry", "stats": ["pts"], "season": "2023-24",
                         "home_away": "home"}),
    ("Wembanyama blocks per game vs SAC",
     "player_averages", {"player": "Victor Wembanyama", "stats": ["blk"], "opponent": "SAC"}),
    ("Anthony Edwards stats",
     "player_averages", {"player": "Anthony Edwards", "stats": ["pts", "reb", "ast"]}),
    ("What is LeBron James's career scoring?",
     "career_stat", {"player": "LeBron James", "stats": ["pts"]}),
    ("Shai Gilgeous-Alexander career points",
     "career_stat", {"player": "Shai Gilgeous-Alexander", "stats": ["pts"]}),
    ("top 5 in 3P% with at least 200 3-point attempts",
     "league_leaders", {"stat": "fg3_pct", "min": {"fg3a": 200}, "limit": 5}),
    ("who has the most steals",
     "league_leaders", {"stat": "stl"}),
    ("Who scored the most total points this season?",
     "league_leaders", {"stat": "pts", "season": "2026-27", "per": "total"}),
    ("Which Lakers player leads in rebounds?",
     "league_leaders", {"stat": "reb", "team": "LAL"}),
    ("Career-high Steph Curry",
     "best_games", {"player": "Stephen Curry", "stat": "pts"}),
    ("Most points in a game Steph Curry",
     "best_games", {"player": "Stephen Curry", "stat": "pts"}),
    ("What's Jokic's career high in assists against the Lakers?",
     "best_games", {"player": "Nikola Jokić", "stat": "ast", "opponent": "LAL"}),
    ("Luka's top 3 single game rebound totals",
     "best_games", {"player": "Luka Dončić", "stat": "reb", "limit": 3}),
    # compare_players
    ("Curry vs Luka points per game",
     "compare_players", {"players": ["Stephen Curry", "Luka Dončić"], "stats": ["pts"]}),
    ("Compare Jokic and Embiid rebounds and assists",
     "compare_players", {"players": ["Nikola Jokić", "Joel Embiid"], "stats": ["reb", "ast"]}),
    ("Steph Curry vs Luka Doncic 3P% against the Lakers",
     "compare_players", {"players": ["Stephen Curry", "Luka Dončić"], "stats": ["fg3_pct"],
                         "opponent": "LAL"}),
    # record
    ("What's Luka's record when he scores 40+?",
     "record", {"player": "Luka Dončić", "conditions": {"pts": 40}}),
    ("Curry's record against the Lakers",
     "record", {"player": "Stephen Curry", "opponent": "LAL"}),
    ("Jokic win percentage in triple-doubles this season",
     "record", {"player": "Nikola Jokić", "conditions": {"pts": 10, "reb": 10, "ast": 10},
                "season": "2026-27"}),
    # streak
    ("Jokic's longest streak of triple-doubles",
     "streak", {"player": "Nikola Jokić", "conditions": {"pts": 10, "reb": 10, "ast": 10}}),
    ("How many 30 point games in a row has Luka had?",
     "streak", {"player": "Luka Dončić", "conditions": {"pts": 30}}),
    # recent_games
    ("Curry's last 10 games",
     "recent_games", {"player": "Stephen Curry", "n": 10}),
    ("How has Luka played lately?",
     "recent_games", {"player": "Luka Dončić", "n": 5}),
    ("Jokic rebounds last 5 games",
     "recent_games", {"player": "Nikola Jokić", "n": 5, "stats": ["reb"]}),
    # seasons
    ("Curry points last season",
     "player_averages", {"player": "Stephen Curry", "stats": ["pts"], "season": "2025-26"}),
    ("Who leads in assists last season?",
     "league_leaders", {"stat": "ast", "season": "2025-26"}),
    # all_nba
    ("Are superstars older now than earlier?",
     "all_nba", {"superstars": True, "view": "age_trend"}),
    ("What's the average age of an All-NBA player nowadays?",
     "all_nba", {"view": "age_trend"}),
    ("Oldest All-NBA players", "all_nba", {"view": "oldest"}),
    ("Youngest All-NBA first team players", "all_nba", {"team": "1st", "view": "youngest"}),
    ("oldest all nba player in the 2010s", "all_nba", {"decade": 2010, "view": "oldest"}),
    ("How old were the 2025-26 All-NBA teams?",
     "all_nba", {"season": "2025-26", "view": "season"}),
    ("How many All-NBA teams does LeBron have?",
     "all_nba", {"player": "LeBron James", "view": "player"}),
    ("Most first team All-NBA in the 90s",
     "all_nba", {"team": "1st", "decade": 1990, "view": "most"}),
    ("What has been the average career length of All-NBA players over time?",
     "all_nba", {"view": "career_length"}),
    ("Do superstars' careers last longer now?",
     "all_nba", {"superstars": True, "view": "career_length"}),
    # all_time
    ("will anyone beat curry's 3PT FG record?", "all_time", {"stat": "fg3m", "chase": True, "players": ["Stephen Curry"]}),
    ("Can anyone break LeBron's scoring record?", "all_time", {"stat": "pts", "chase": True, "players": ["LeBron James"]}),
    ("Who has the most career points?", "all_time", {"stat": "pts"}),
    ("all-time leaders in blocks", "all_time", {"stat": "blk"}),
    ("Where does LeBron rank all-time in assists?",
     "all_time", {"stat": "ast", "player": "LeBron James"}),
    ("top 5 all time 3 pointers", "all_time", {"stat": "fg3m", "limit": 5}),
    ("How many 3 pointers does Curry have this season?",
     "player_averages", {"player": "Stephen Curry", "stats": ["fg3m"], "season": "2026-27"}),
    # last game, splits, double-doubles, age, league-wide single games
    ("Jokic stats in his last game", "recent_games", {"player": "Nikola Jokić", "n": 1}),
    ("Anthony Edwards scoring average at home vs away", "player_averages",
     {"player": "Anthony Edwards", "stats": ["pts"], "split": {"home_away": ["home", "away"]}}),
    ("Giannis free throw percentage this season vs last season", "player_averages",
     {"player": "Giannis Antetokounmpo", "stats": ["ft_pct"],
      "split": {"season": ["2026-27", "2025-26"]}}),
    ("Wemby blocks per game compared to last year", "player_averages",
     {"player": "Victor Wembanyama", "stats": ["blk"], "split": {"season": ["2026-27", "2025-26"]}}),
    ("How many double-doubles does Jokic have?",
     "game_count", {"player": "Nikola Jokić", "conditions": {"double_double": True}}),
    ("How old is LeBron?", "age", {"player": "LeBron James"}),
    ("Who's the leading scorer on the Celtics?", "league_leaders", {"stat": "pts", "team": "BOS"}),
    ("Most assists in a game this season", "player_record", {"stat": "ast", "season": CURRENT_SEASON}),
    # things it should not try to answer
    ("what is the meaning of life", "unknown", {}),
    ("who is better, the heat or the magic", "unknown", {}),
    # short count phrasings, no "how many"
    ("Shai Gilgeous-Alexander 40-point games", "game_count",
     {"player": "Shai Gilgeous-Alexander", "conditions": {"pts": 40}}),
    ("Jokic triple doubles", "game_count",
     {"player": "Nikola Jokić", "conditions": {"pts": 10, "reb": 10, "ast": 10}}),
    ("Curry 10-three games", "game_count", {"player": "Stephen Curry", "conditions": {"fg3m": 10}}),
    ("Kobe 40 point games", "game_count", {"player": "Kobe Bryant", "conditions": {"pts": 40}}),
    ("Curry last three games", "recent_games", {"player": "Stephen Curry", "n": 3}),
    # technicals, flagrants, ejections (ESPN counts)
    ("most technical fouls this season", "discipline", {"stat": "tech"}),
    ("how many techs does Draymond Green have", "discipline",
     {"stat": "tech", "player": "Draymond Green"}),
    ("who has been ejected the most", "discipline", {"stat": "ejections"}),
    ("Lakers flagrant fouls", "discipline", {"stat": "flagrant", "team": "LAL"}),
    ("Wemby vs Wilt at the same age", "compare_at_age",
     {"players": ["Victor Wembanyama", "Wilt Chamberlain"], "stats": ["pts", "reb", "ast"]}),
    ("lebron vs kobe championships at 25", "compare_at_age",
     {"players": ["LeBron James", "Kobe Bryant"], "stats": ["pts", "reb", "ast"], "age": 25,
      "honors": ["title"]}),
    ("Jordan vs LeBron all star and mvps at 30", "compare_at_age",
     {"players": ["Michael Jordan", "LeBron James"], "stats": ["pts", "reb", "ast"], "age": 30,
      "honors": ["mvp", "all_star"]}),
    ("Kobe vs LeBron all-nba and finals mvp by 25", "compare_at_age",
     {"players": ["Kobe Bryant", "LeBron James"], "stats": ["pts", "reb", "ast"], "age": 25,
      "honors": ["finals_mvp", "all_nba"]}),
    ("best-ever regular season record", "team_record", {"kind": "best"}),
    ("worst record ever", "team_record", {"kind": "worst"}),
    ("Lakers best record", "team_record", {"kind": "best", "team": "LAL"}),
    ("best record this season", "team_record", {"kind": "best", "season": "2026-27"}),
    ("will a team ever beat 73-9?", "projection", {"key": "team_wins74"}),
    ("bulls 1996 record", "team_record", {"kind": "season", "team": "CHI", "season": "1995-96"}),
    ("Lakers record this season", "team_record", {"kind": "season", "team": "LAL", "season": "2026-27"}),
    ("popovich record", "coach", {"kind": "record", "coach": "Gregg Popovich"}),
    ("kerr record", "coach", {"kind": "record", "coach": "Steve Kerr"}),
    ("phil jackson record", "coach", {"kind": "record", "coach": "Phil Jackson"}),
    ("Kidd's record when he scores 20", "record", {"player": "Jason Kidd", "conditions": {"pts": 20}}),
    ("lebron stats 20 years old", "player_averages",
     {"player": "LeBron James", "stats": ["pts", "reb", "ast"], "age": 20}),
    ("lebron at age 20", "player_averages",
     {"player": "LeBron James", "stats": ["pts", "reb", "ast"], "age": 20}),
    ("LeBron career points by 25", "career_stat",
     {"player": "LeBron James", "stats": ["pts"], "through_age": 25}),
    ("how many 40 point games did Kobe have before 25", "game_count",
     {"player": "Kobe Bryant", "conditions": {"pts": 40}, "through_age": 24}),
    ("how old is lebron", "age", {"player": "LeBron James"}),
    ("best mvp seasons by PER", "advanced_stats", {"stat": "per", "mvp": True}),
    ("LeBron career win shares", "advanced_stats", {"stat": "ws", "player": "LeBron James"}),
    ("highest BPM season", "advanced_stats", {"stat": "bpm"}),
    ("best per this season", "advanced_stats", {"stat": "per", "season": "2026-27"}),
    ("LeBron points per game", "player_averages", {"player": "LeBron James", "stats": ["pts"]}),
    ("best playoff campaigns", "playoff_campaigns", {"by": "per"}),
    ("Lakers vs Celtics all time record", "team_matchup", {"teams": ["LAL", "BOS"]}),
    ("Mavericks vs 76ers key stats", "team_matchup", {"teams": ["DAL", "PHI"], "focus": "stats"}),
    ("Hawks offensive rebounding vs the Nuggets", "team_matchup",
     {"teams": ["ATL", "DEN"], "focus": "factor", "factor": "orb_pct"}),
    ("Darius Acuff Jr. record vs the Thunder", "record", {"player": "Darius Acuff Jr.", "opponent": "OKC"}),
    ("kawhi leonard this season", "player_averages",
     {"player": "Kawhi Leonard", "stats": ["pts", "reb", "ast"], "season": "2026-27"}),
    ("kawhi leonard 26-27", "player_averages",
     {"player": "Kawhi Leonard", "stats": ["pts", "reb", "ast"], "season": "2026-27"}),
    ("curry vs klay thompson shooting", "compare_shots", {"players": ["Stephen Curry", "Klay Thompson"]}),
    ("curry vs klay", "compare_players",
     {"players": ["Stephen Curry", "Klay Thompson"], "stats": ["pts", "reb", "ast"]}),
    ("which team does lebron lose the most to?", "record_by_opponent", {"player": "LeBron James", "sort": "losses"}),
    ("which team has lebron beaten the most", "record_by_opponent", {"player": "LeBron James", "sort": "wins"}),
    ("curry toughest opponent", "record_by_opponent", {"player": "Stephen Curry", "sort": "worst"}),
    ("lebron defensive stats", "defense", {"player": "LeBron James"}),
    ("best defenders this season", "defense", {"kind": "season", "season": "2026-27"}),
    ("best defensive player of all time", "defense", {"kind": "all_time"}),
    ("best defensive seasons ever", "defense", {"kind": "seasons"}),
    ("Lakers defensive rating", "defense", {"team": "LAL"}),
    ("what do the lakers struggle with", "team_profile", {"team": "LAL"}),
    ("why do the bucks lose", "team_profile", {"team": "MIL"}),
    ("How rare is a 40-point triple-double?", "big_game", {"line": {"pts": 40, "reb": 10, "ast": 10}}),
    ("Tyrese Haliburton injury history", "availability", {"player": "Tyrese Haliburton"}),
    ("how many games has Embiid missed", "availability", {"player": "Joel Embiid"}),
    ("steph curry injuries", "availability", {"player": "Stephen Curry", "now": True}),
    ("is steph curry hurt?", "availability", {"player": "Stephen Curry", "now": True}),
    ("when will Embiid be back?", "availability", {"player": "Joel Embiid", "now": True}),
    ("Luka Dončić usage and turnovers", "usage", {"player": "Luka Dončić"}),
    ("luka turnover rate", "usage", {"player": "Luka Dončić"}),
    ("Is Scottie Barnes breaking out?", "breakout", {"player": "Scottie Barnes"}),
    ("cavs 2008-09", "team_record", {"kind": "season", "team": "CLE", "season": "2008-09"}),
    ("are the hornets winning recently?", "team_form", {"team": "CHA"}),
    ("cooper flagg playmaking", "playmaking", {"player": "Cooper Flagg"}),
    ("cavs 1990-1991", "team_record", {"kind": "season", "team": "CLE", "season": "1990-91"}),
    ("sonics 1990-1991", "team_record", {"kind": "season", "team": "OKC", "season": "1990-91"}),
    ("lebron james 50-point playoff games", "game_count", {"player": "LeBron James", "conditions": {"pts": 50}, "playoffs": True}),
    ("highest usage rate", "advanced_stats", {"stat": "usg_pct", "season": CURRENT_SEASON}),
    ("luka stats since trade", "player_averages", {"player": "Luka Dončić", "stats": ["pts", "reb", "ast"], "since": "trade"}),
    ("cooper flagg shooting", "shooting", {"player": "Cooper Flagg"}),
    ("cooper flagg field goal percentage", "player_averages", {"player": "Cooper Flagg", "stats": ["fg_pct"]}),
    ("which teams have the biggest injury problems?", "injuries", {}),
    ("raptors injuries", "injuries", {"team": "TOR"}),
    ("lebron stats since dec 25, 2018", "player_averages", {"player": "LeBron James", "stats": ["pts", "reb", "ast"], "since": "2018-12-25"}),
    ("who has the most 30-point games?", "big_game", {"line": {"pts": 30}, "most": True, "season": CURRENT_SEASON}),
    ("who has the most 30-point games ever?", "big_game", {"line": {"pts": 30}, "most": True}),
    ("most 60 point games in nba history", "big_game", {"line": {"pts": 60}, "most": True}),
    ("most 60-point games all time", "big_game", {"line": {"pts": 60}, "most": True}),
    ("most 40 point games since 2010", "big_game", {"line": {"pts": 40}, "most": True, "since": "2010-01-01"}),
    ("who is breaking out this season?", "breakout", {"season": CURRENT_SEASON}),
    # a team's record when its player hits a line: the team is his own, attempts aren't makes
    ("how much do the warriors win when curry has 10 3FGA", "record",
     {"player": "Stephen Curry", "conditions": {"fg3a": 10}, "team": "GSW"}),
    ("warriors record when curry takes 10 threes", "record",
     {"player": "Stephen Curry", "conditions": {"fg3a": 10}, "team": "GSW"}),
    ("warriors record when curry makes 8 threes", "record",
     {"player": "Stephen Curry", "conditions": {"fg3m": 8}, "team": "GSW"}),
    ("how often do the lakers win when lebron has a triple double", "record",
     {"player": "LeBron James", "conditions": {"pts": 10, "reb": 10, "ast": 10}, "team": "LAL"}),
    ("curry record vs the lakers", "record", {"player": "Stephen Curry", "opponent": "LAL"}),
    ("best offensive rebounding", "league_leaders", {"stat": "oreb"}),
    ("points leaderboard", "league_leaders", {"stat": "pts"}),
    ("best free throw shooters", "league_leaders", {"stat": "ft_pct", "min": {"fta": 75}}),
    ("best shooters", "league_leaders", {"stat": "ts_pct"}),
    ("who leads in defensive rebounding", "league_leaders", {"stat": "dreb"}),
    ("gobert defensive win shares", "advanced_stats", {"stat": "dws", "player": "Rudy Gobert"}),
    ("jordan 95-96", "player_averages",
     {"player": "Michael Jordan", "stats": ["pts", "reb", "ast"], "season": "1995-96"}),
    ("kobe vs jordan dpoy by 30", "compare_at_age",
     {"players": ["Kobe Bryant", "Michael Jordan"], "stats": ["pts", "reb", "ast"], "age": 30, "honors": ["dpoy"]}),
    ("when do the Lakers play next", "team_schedule", {"team": "LAL"}),
    ("lebron vs embiid head to head", "player_h2h", {"players": ["LeBron James", "Joel Embiid"]}),
    ("curry vs lebron at 36 years old", "compare_at_age",
     {"players": ["Stephen Curry", "LeBron James"], "stats": ["pts", "reb", "ast"], "age": 36, "exact": True}),
    ("curry vs lebron through age 36", "compare_at_age",
     {"players": ["Stephen Curry", "LeBron James"], "stats": ["pts", "reb", "ast"], "age": 36}),
    ("LeBron record vs the Sixers", "record", {"player": "LeBron James", "opponent": "PHI"}),
    ("best Finals runs", "playoff_campaigns", {"by": "per", "finals": True}),
    ("LeBron best playoff run", "playoff_campaigns", {"by": "per", "player": "LeBron James"}),
    ("Jordan Poole stats this season", "player_averages",
     {"player": "Jordan Poole", "stats": ["pts", "reb", "ast"], "season": "2026-27"}),
    ("Michael Jordan vs Kobe by age 30", "compare_at_age",
     {"players": ["Michael Jordan", "Kobe Bryant"], "stats": ["pts", "reb", "ast"], "age": 30}),
    # games his team won or lost
    ("What is Wembanyama's field goal percentage in wins?",
     "player_averages", {"player": "Victor Wembanyama", "stats": ["fg_pct"], "result": "W"}),
    ("Jokic points in losses",
     "player_averages", {"player": "Nikola Jokić", "stats": ["pts"], "result": "L"}),
    ("What did Curry average in wins vs losses in 2015-16?",
     "player_averages", {"player": "Stephen Curry", "stats": ["pts", "reb", "ast"], "season": "2015-16",
                         "split": {"result": ["W", "L"]}}),
    # "vs last" is last season; Christmas is a date
    ("Giannis free throw percentage this season vs last",
     "player_averages", {"player": "Giannis Antetokounmpo", "stats": ["ft_pct"],
                         "split": {"season": ["2026-27", "2025-26"]}}),
    # the season / game a question asks for, not an average
    ("In which season did Luka average the most assists?",
     "best_season", {"player": "Luka Dončić", "stat": "ast"}),
    ("Luka's highest-scoring game against the Celtics",
     "best_games", {"player": "Luka Dončić", "stat": "pts", "opponent": "BOS"}),
    ("How many total points did LeBron score in the 2019-20 season?",
     "player_averages", {"player": "LeBron James", "stats": ["pts"], "season": "2019-20", "totals": True}),
    ("Who has the most triple-doubles in the league this season?",
     "big_game", {"line": {"pts": 10, "reb": 10, "ast": 10}, "most": True, "season": "2026-27"}),
    ("When Wemby blocks 7 shots, does his team usually win?",
     "record", {"player": "Victor Wembanyama", "conditions": {"blk": 7}}),
    ("How many games has Embiid played this season?", "availability", {"player": "Joel Embiid"}),
    # a surname several current players share: ask, don't guess
    ("Herro vs Murray points per game in 2023-24",
     "ambiguous", {"name": "Murray", "options": ["Jamal Murray", "Dejounte Murray", "Keegan Murray",
                                                  "Kris Murray", "Lamond Murray"]}),
    # ...unless one has far the bigger career
    ("Edwards scoring at home vs away",
     "player_averages", {"player": "Anthony Edwards", "stats": ["pts"],
                         "split": {"home_away": ["home", "away"]}}),
]

# question -> text the answer must contain (needs a seeded courtside.db)
# question -> regex the answer must match. Stats change as games are played,
# so these stick to settled history or check the shape of the answer.
ANSWER_CASES = [
    ("Steph Curry's best 3-point shooting season with at least 400 attempts",
     r"was 2015-16, at 45\.4%\.$"),
    ("Career-high Steph Curry", r"most points in a game is 62, vs the .* on Jan 3, 2021"),
    ("Curry's 2015-16 points per game", r"^Stephen Curry averaged 30\.1 PPG in 2015-16\.$"),
    ("How many 30-point games does Luka have against the Lakers?", r"has \d+ games with 30\+ points vs the Lakers"),
    ("What are Jokić's rebound numbers against the Celtics?", r"averaged \d+\.\d RPG vs the Celtics"),
    ("Curry vs Luka points per game", r"^(Dončić|Curry) averaged \d+\.\d PPG; (Dončić|Curry) \d+\.\d PPG\.$"),
    ("What's Luka's record when he scores 40+?", r"teams are \d+-\d+ in games with 40\+ points"),
    ("Jokic's longest streak of triple-doubles", r"is \d+\.$"),
    ("Curry's last 10 games", r"over his last 10 games\.$"),
    ("Who leads in assists last season?", r"only loaded for this season"),
    ("who leads the league in points", r"leads the NBA with [\d.]+ PPG this season(, just ahead of .*)?\.$"),
    ("lebron vs kobe championships at 25",
     r"^Through age 25, LeBron James had no titles; Kobe Bryant had 3 titles\.$"),
    ("Michael Jordan vs LeBron rings by 30", r"Michael Jordan had 3 titles; LeBron James had 2 titles"),
    ("best-ever regular season record",
     r"^The best regular-season record ever is 73-9, by the 2015-16 Golden State Warriors\.$"),
    ("worst record ever", r"7-59, by the 2011-12 Charlotte Bobcats"),
    ("best mvp seasons by PER", r"^The best MVP season by PER is Nikola Jokić's 2021-22, at 32\.8\.$"),
    ("best playoff campaigns", r"^The best playoff run by PER was LeBron James' 3\d\.\d in 2008-09\.$"),
    ("lebron stats 20 years old", r"^LeBron James averaged [\d.]+ PPG.* at age 20\.$"),
    ("how many 40 point games did Kobe have by age 25", r"^Kobe Bryant has \d+ games with 40\+ points through age 25\.$"),
    ("Curry record this season", r"^The Warriors are \d+-\d+ with Stephen Curry this season( and \d+-\d+ without him)?\.$"),
    ("bulls 1996 record", r"^The 1995-96 Chicago Bulls went 72-10\.$"),
    ("curry vs lebron at 36 years old", r"^At age 36, Stephen Curry averaged [\d.]+ PPG.*; LeBron James averaged"),
    ("lebron vs kobe mvps at 25", r"^Through age 25, LeBron James had 2 MVPs; Kobe Bryant had no MVPs\.$"),
    ("Jordan vs LeBron all-nba by 30", r"^Through age 30, Michael Jordan had 8 All-NBA teams; LeBron James had 11"),
    ("Wemby vs Wilt at the same age", r"^In their \d\w\w seasons, Victor Wembanyama"),
    ("Are superstars older now than earlier?",
     r"^(Yes|No|About|Only at the far end)"),
    ("How many All-NBA teams does LeBron have?", r"LeBron James has \d+ All-NBA selections"),
    ("Who has the most All-NBA selections?", r"LeBron James has the most All-NBA selections"),
    ("All-NBA 2003-04", r"averaged \d+\.\d years old"),
    ("will anyone beat curry's 3PT FG record?",
     r"^(Likely|Possibly|Unlikely): .*Stephen Curry's [\d,]+ 3-pointers"),
    ("Who has the most career points?", r"is the all-time leader in points with [\d,]+"),
    ("Where does LeBron rank all-time in assists?", r"LeBron James is #\d+ all-time in assists"),
    ("what is the meaning of life", r"not capable"),
    ("Curry FG% in 2015-16 vs 2016-17", r"^Stephen Curry averaged 50\.4 FG% in 2015-16, vs\. "),
    ("How many double-doubles did Jokic have in 2021-22?", r"^Nikola Jokić has \d+ games with a double-double in 2021-22"),
]


# cases that need the seeded courtside.db: coaches (coach_stints), last names
# that only resolve against this season's players, and rookies newer than
# nba_api's bundled list. CI runs without the database, so these are skipped
# there (and run anywhere seed.py has been run).
NEEDS_DB = {"popovich record", "kerr record", "phil jackson record",
            "Kidd's record when he scores 20", "Darius Acuff Jr. record vs the Thunder",
            # surnames are resolved by career points, from career_totals
            "Herro vs Murray points per game in 2023-24", "Edwards scoring at home vs away"}


def _cases():
    if _seeded():
        return PARSE_CASES
    skipped = [q for q, _, _ in PARSE_CASES if q in NEEDS_DB]
    if skipped:
        print(f"  skipped {len(skipped)} case(s) that need the seeded courtside.db: {skipped}")
    return [c for c in PARSE_CASES if c[0] not in NEEDS_DB]


def test_most_games_isnt_narrowed_silently():
    for q in ("most 50 point games at home ever", "who has the most 40 point games against the Celtics", "Lakers most 50 point games", "most 120 point games by a team", "most triple doubles by age 25"):
        assert parse(q)[0] != "big_game", q


def test_parse_cases():
    failures = []
    for question, category, params in _cases():
        got = parse(question)
        if got != (category, params):
            failures.append(f"{question!r}\n    expected {(category, params)}\n    got      {got}")
    assert not failures, "\n".join(failures)


def _seeded():
    """A courtside.db with game logs. Other tests' ask() calls can create an
    empty file, so check for the table, not the file."""
    import sqlite3
    path = ROOT / "courtside.db"
    if not path.exists():
        return False
    with sqlite3.connect(path) as conn:
        return conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' "
                            "AND name = 'games'").fetchone() is not None


def test_answer_cases():
    if not _seeded():
        print("  skipped: courtside.db has no game logs (run seed.py)")
        return
    for question, expected in ANSWER_CASES:
        answer = ask(question)["answer"]
        assert re.search(expected, answer), f"{question!r}: {answer!r} doesn't match {expected!r}"


# words the rules skip, which send a question to the LLM fallback
UNREAD_CASES = [
    ("What is Wembanyama's field goal percentage in blowouts?", ["blowouts"]),
    ("Who has more triple-doubles, Jokic or LeBron?", ["triple", "doubles"]),
    ("LeBron points per game in his 23rd season", ["23rd"]),
]


def test_unread_words():
    # every PARSE_CASES question is fully read by the category it parses to
    noisy = [(q, unread_words(q, c)) for q, c, _ in _cases() if unread_words(q, c)]
    assert not noisy, f"rules skipped words in: {noisy}"
    for question, expected in UNREAD_CASES:
        got = unread_words(question, parse(question)[0])
        assert got == expected, f"{question!r}: expected {expected}, got {got}"
    # unparsed questions have nothing to skip; they fall back anyway
    assert unread_words("what is the meaning of life", "unknown") == []


def test_rules_registry():
    """Every rule's category has a handler, and the registry is the only route."""
    from engine import parser as P
    missing = {r.category for r in P.RULES} - set(handlers.HANDLERS)
    assert not missing, f"rules with no handler: {missing}"
    assert set(P.CATEGORY_WORDS) <= set(handlers.HANDLERS)
    assert len({r.fn.__name__ for r in P.RULES}) == len(P.RULES), "two rules share a name"


def test_dates_and_seasons():
    from engine.parser import _date_range
    since, _, rest = _date_range("LeBron stats since Christmas")
    assert since.endswith("-12-25") and "christmas" not in rest.lower()


def test_failures_are_logged_with_the_question():
    before = len(handlers.failed_queries)
    ask("Who leads in assists in 2025-26?")  # only 2026-27 league stats are loaded
    ask("what is the meaning of life")
    lines = handlers._FAILED_PATH.read_text().splitlines()[-2:]
    import json
    first, second = map(json.loads, lines)
    assert first["question"] == "Who leads in assists in 2025-26?" and first["reason"]
    assert first["category"] == "league_leaders"
    assert second["question"] == "what is the meaning of life"
    assert len(handlers.failed_queries) == before + 2


if __name__ == "__main__":
    failed = 0
    for test in (test_parse_cases, test_unread_words, test_rules_registry, test_dates_and_seasons,
                 test_failures_are_logged_with_the_question,
                 test_answer_cases):
        try:
            test()
            print(f"PASS {test.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {test.__name__}\n{e}")
    sys.exit(1 if failed else 0)
