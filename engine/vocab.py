"""Word lists the question parser matches against.

Everything is lowercase, accent-free, with hyphens written as spaces, the same
way parser.normalize() rewrites questions. Add to these when a question in
failed_queries uses a word the parser didn't know.
"""

# The season the league_stats table holds and "this season" refers to.
# seed.py imports this, so change it here when a new season starts.
CURRENT_SEASON = "2026-27"

# Team abbreviation -> words fans use for it. "la" / "los angeles" are left out
# on purpose because they could mean the Lakers or the Clippers.
TEAMS = {
    "ATL": ["hawks", "atlanta"],
    "BOS": ["celtics", "boston", "celts"],
    "BKN": ["nets", "brooklyn", "new jersey"],
    "CHA": ["hornets", "charlotte", "bobcats"],
    "CHI": ["bulls", "chicago"],
    "CLE": ["cavaliers", "cavs", "cleveland"],
    "DAL": ["mavericks", "mavs", "dallas"],
    "DEN": ["nuggets", "denver"],
    "DET": ["pistons", "detroit"],
    "GSW": ["warriors", "golden state", "dubs"],
    "HOU": ["rockets", "houston"],
    "IND": ["pacers", "indiana"],
    "LAC": ["clippers", "clips"],
    "LAL": ["lakers"],
    "MEM": ["grizzlies", "grizz", "memphis", "vancouver"],
    "MIA": ["heat", "miami"],
    "MIL": ["bucks", "milwaukee"],
    "MIN": ["timberwolves", "wolves", "minnesota"],
    "NOP": ["pelicans", "pels", "new orleans"],
    "NYK": ["knicks", "new york"],
    "OKC": ["thunder", "oklahoma city", "okc", "supersonics", "sonics", "seattle"],
    "ORL": ["magic", "orlando"],
    "PHI": ["76ers", "sixers", "philadelphia", "philly"],
    "PHX": ["suns", "phoenix"],
    "POR": ["trail blazers", "blazers", "portland"],
    "SAC": ["kings", "sacramento"],
    "SAS": ["spurs", "san antonio"],
    "TOR": ["raptors", "toronto"],
    "UTA": ["jazz", "utah"],
    "WAS": ["wizards", "washington", "bullets"],
}

# Phrase -> stat column. Longer phrases are matched first, so "3 point
# attempts" wins over "3 point" and "free throw percentage" over "free throws".
STATS = {
    "pts": ["points", "point", "pts", "pt", "ppg", "scoring", "scored", "score",
            "scorer", "scorers"],
    "reb": ["rebounds", "rebound", "rebounding", "boards", "reb", "rebs", "rpg",
            "rebounder", "rebounders"],
    "ast": ["assists", "assist", "dimes", "ast", "apg", "passer", "passers"],
    "stl": ["steals", "steal", "stl", "spg"],
    "blk": ["blocks", "block", "blocked shots", "blk", "bpg", "shot blocker",
            "shot blockers"],
    "tov": ["turnovers", "turnover", "tov", "giveaways"],
    "min": ["minutes", "minute", "mins", "mpg"],
    "oreb": ["offensive rebounds", "offensive rebounding", "offensive boards", "offensive rebound"],
    "dreb": ["defensive rebounds", "defensive boards", "defensive rebounding"],
    "fg3m": ["3 pointers", "3 pointer", "threes", "three pointers", "three pointer",
             "3s", "3pm", "made threes", "made 3s", "triples", "3pt", "3pt fg", "3pt fgs",
             "3 pt fg", "3 pt", "3pt field goals", "3 point field goals",
             "three point field goals", "3 point", "three point", "3 pt makes", "3pt makes"],
    "fg3a": ["3 point attempts", "three point attempts", "3pa", "3 pt attempts",
             "three attempts", "3 attempts", "3fga", "3pt attempts", "3 pt fga", "3pt fga",
             "3 point shots", "three point shots", "3 point tries", "attempted threes",
             "three point fga", "3 point fga"],
    "fg3_pct": ["3 point percentage", "three point percentage", "3p%", "3pt%",
                "3 pt%", "3pt fg%", "3 pt fg%", "3 point shooting", "three point shooting",
                "shooting from three", "shooting from deep", "from three", "from deep"],
    "fga": ["field goal attempts", "shot attempts", "fga"],
    "fgm": ["field goals made", "made field goals", "fgm", "field goals"],
    "fg_pct": ["field goal percentage", "fg%", "fg percentage", "shooting percentage",
               "shooting", "efficiency"],
    "ftm": ["free throws made", "made free throws", "free throws", "ftm"],
    "fta": ["free throw attempts", "fta"],
    "ft_pct": ["free throw percentage", "ft%", "free throw shooting"],
    "plus_minus": ["plus minus"],
}

# "attempts" on its own means the attempts behind whatever percentage was asked
# about ("best 3 point shooting season with at least 400 attempts").
ATTEMPTS_WORDS = ["attempts", "attempted", "shots"]
ATTEMPTS_FOR = {"fg3_pct": "fg3a", "fg_pct": "fga", "ft_pct": "fta"}

# Short names fans use that aren't a unique last name.
NICKNAMES = {
    "steph": "Stephen Curry",
    "klay": "Klay Thompson",
    "luka": "Luka Dončić",
    "lebron": "LeBron James",
    "bron": "LeBron James",
    "giannis": "Giannis Antetokounmpo",
    "sga": "Shai Gilgeous-Alexander",
    "shai": "Shai Gilgeous-Alexander",
    "wemby": "Victor Wembanyama",
    "kd": "Kevin Durant",
    "ad": "Anthony Davis",
    "jokic": "Nikola Jokić",
    "joker": "Nikola Jokić",
    "embiid": "Joel Embiid",
    "jimmy": "Jimmy Butler III",
    "ant": "Anthony Edwards",
    "ja": "Ja Morant",
    "kawhi": "Kawhi Leonard",
    "cade": "Cade Cunningham",
    "tatum": "Jayson Tatum",
    "brunson": "Jalen Brunson",
    "dame": "Damian Lillard",
    "book": "Devin Booker",
    # legends ("magic" is left out: it's also the Orlando Magic)
    "kobe": "Kobe Bryant",
    "mj": "Michael Jordan",
    "jordan": "Michael Jordan",   # what fans mean; "Jordan Poole" still wins as a full name
    "shaq": "Shaquille O'Neal",
    "kareem": "Kareem Abdul-Jabbar",
    "wilt": "Wilt Chamberlain",
    "hakeem": "Hakeem Olajuwon",
    "dirk": "Dirk Nowitzki",
    "cp3": "Chris Paul",
    "melo": "Carmelo Anthony",
}

# Words that are also active players' last names but usually aren't meant that
# way in a question. Use the full name for these players.
NOT_NAMES = {
    "free",       # "free throws", not World B. Free
    "key",        # "key stats", not Tyreke Key
    "christmas",  # the day, not Dionte Christmas
    # this season's last names that are also words, or belong to someone more famous
    "fall", "sharp", "graves", "sellers", "nickel", "potter", "dix", "peat", "ike", "kent",
    "carr", "austin", "nelson", "ryan",
    "young", "green", "brown", "white", "black", "holiday", "bridges", "hunter",
    "walker", "wells", "hart", "ball", "mann", "love", "post", "small", "battle",
    "grant", "fox", "cain", "allen", "james", "jordan", "jones", "smith", "martin",
    "thomas", "miller", "davis", "harris", "johnson", "williams", "price", "dick",
}

# Common question words, never treated as a player's last name.
STOPWORDS = {
    "the", "a", "an", "how", "many", "much", "who", "what", "which", "when", "in",
    "of", "on", "at", "to", "for", "by", "has", "have", "had", "does", "did", "do",
    "is", "was", "are", "with", "against", "vs", "versus", "this", "that", "his",
    "her", "their", "season", "seasons", "game", "games", "per", "league", "most",
    "best", "worst", "top", "career", "average", "averages", "averaging", "numbers",
    "stats", "least", "more", "or", "and", "than", "over", "under", "home", "road",
    "away", "total", "totals", "among", "players", "player", "leads", "leader",
    "leaders", "lead", "ever", "all", "time", "year", "highest", "lowest", "fewest",
    "long", "king", "will", "night", "nights", "get", "got", "put", "up", "dropped",
}
