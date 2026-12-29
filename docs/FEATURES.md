# What Courtside answers, in detail

Every question category with examples, the filters that work across them, and how each feature gets its numbers. The [README](../README.md) has the short version.

## Categories

| Category | Example |
|---|---|
| `player_averages` | What are Jokić's rebound numbers against the Celtics? · Giannis free throw percentage this season vs last season · Edwards scoring at home vs away |
| `game_count` | How many triple-doubles does Jokic have this season? · How many double-doubles does Jokic have? |
| `best_season` | Steph Curry's best 3-point shooting season with at least 400 attempts |
| `best_games` | Most points in a game Steph Curry |
| `career_stat` | Shai Gilgeous-Alexander career points |
| `league_leaders` | Who leads the league in assists among players averaging 30+ minutes? |
| `compare_players` | Curry vs Luka points per game · Scottie Pippen vs Kawhi Leonard (with career honors) |
| `without` | Lakers without Luka · Warriors with and without Curry last season |
| `power_rankings` | Power rankings · Are the Celtics real contenders? · Spurs injury risk |
| `season_wins` | Will the Spurs win 60 games? · How many games will the Lakers win? |
| `award_race` | MVP race · Who should win DPOY this season? · Where does Luka rank in the MVP race? |
| `clutch` | Who's the most clutch player this season? · Luka clutch stats |
| `former_teams` | LeBron record against former teams · How does Durant do vs his old teams? |
| `series_recap` | What decided the 2026 Finals? · Lakers vs Timberwolves playoff recap |
| `expansion` | How do expansion teams do in their first season? · How do relocated teams do? |
| `christmas` | How many finalists didn't play on Christmas? · How many Finals rematches have been played on Christmas? |
| `record_by_opponent` | Which team does LeBron lose the most to? · Which team has LeBron beaten the most · Curry toughest opponent |
| `defense` | LeBron defensive stats · Wemby defense · Best defenders this season · Best defensive seasons ever · Best defensive player of all time · Lakers defensive rating |
| `trade` | The Nuggets are trading Aaron Gordon … to the Clippers for Rui Hachimura … · Grade the Aaron Gordon trade · Who won the Hachimura trade |
| `team_profile` | What do the Lakers struggle with · Why do the Bucks lose · Nuggets strengths and weaknesses |
| `compare_shots` | Curry vs Klay shooting · Where do Curry and Klay shoot · Curry vs Klay shooting 2015-16 |
| `advanced_stats` | Best MVP seasons by PER · LeBron career win shares · Highest BPM season · Jokic VORP 2023 · Best PER this season |
| `playoff_campaigns` | Best playoff campaigns · Best Finals runs · Best playoff runs by true shooting · LeBron best playoff run |
| `team_matchup` | Lakers vs Sixers · Lakers vs Celtics all time record · Mavericks vs 76ers key stats · Hawks offensive rebounding vs the Nuggets |
| `team_schedule` | When do the Lakers play next · Lakers schedule |
| `player_h2h` | LeBron vs Embiid head to head · LeBron vs Curry h2h |
| `team_record` | Best-ever regular season record · Worst record ever · Best record this season · Lakers best record · Bulls 1996 record |
| `compare_at_age` | Wemby vs Wilt at the same age · LeBron vs Kobe championships at 25 · Jordan vs LeBron MVPs and All-NBA by 30 |
| `record` | What's Luka's record when he scores 40+? How much do the Warriors win when Curry takes 10 threes? (his own team named: its record when he does it and when he doesn't) |
| `streak` | Jokic's longest streak of triple-doubles |
| `recent_games` | How has Wembanyama played lately? · Jokic stats in his last game |
| `all_time` | Will anyone beat Curry's 3-point record? · Who has the most career points? · Where does LeBron rank all-time in assists? |
| `age` | How old is LeBron? |
| `big_game` | How rare is a 46-point, 15-rebound game? · How often has anyone had 35 points, 11 assists and 7 rebounds? · Who has the most 40 point games this season? |
| `shot_value` | How many points per shot does Randle score on turnaround jumpers? · Curry points per shot from the corner three · Where does Randle score best? · Randle points per shot at the buzzer |
| `discipline` | Most technical fouls this season · How many techs does Draymond have? · Who has been ejected the most? · Lakers flagrant fouls |
| `all_nba` | Are superstars older now than earlier? · Oldest All-NBA players · How many All-NBA teams does LeBron have? · Average career length of All-NBA players over time |

"Superstars" means All-NBA selections (from `all-nba.csv`, via Basketball
Reference). Ages are on Feb 1 of each season. Age and career-length questions
come with a chart.

Technical fouls, flagrant fouls and ejections aren't in nba_api's box
scores, so `discipline` reads ESPN's player stats: one request for every
player, stored in the `discipline` table and refreshed at most once a day.
This season only.

Filters work across most of these: an opponent ("vs the Lakers", "LAL"), a
season ("2023-24", "26-27", "this season", "last season", or a bare year:
"1996" is the season that ended in 1996, 1995-96), an age ("LeBron stats at 20" is the year
from his 20th birthday to his 21st; "career points by 25" is everything before
he turned 26; "before 25" stops at 25), and "at home" / "on the road".
**Big games** need the league history loaded once
(`venv/bin/python seed.py --history`, a few minutes): every player-game since
1946-47 with 25+ points, 15+ rebounds, 10+ assists, 5+ steals, 5+ blocks or
6+ threes, plus league averages per season. Answers say how often the line
has happened this season and all-time, who did it most, and what it scales
to in other decades (each stat times that decade's league average per team
game over today's). Box scores before about 1965 are missing many rebounds
and assists, steals and blocks start in 1973-74 and threes in 1979-80, so
early counts are low.
In the web app the answer comes with a season-by-season chart: games meeting
the line per season, scaled to today's league size (30 teams × 82 games) so
nine-team seasons compare fairly, with this season's pace highlighted and
seasons with incomplete box scores drawn lighter. Below it, one tile per
decade gives the line scaled to that decade's league averages.

**Page layout.** Three tabs. *Ask* (home) is today and questions: the games
strip, the search box, today's headlines as questions, then every story as a
small card and a row of tools, so a first visit shows them without leaving the
search. *Explore* is everything to browse, one section at a time with its own
link: Stories (`/explore`), Shot comparison (`/explore/shots`, with the two
players in the link), Best primes (`/explore/primes`), How rare?
(`/explore/rarity`), Young players (`/explore/young`) and Projections
(`/explore/projections`; old `#projections` links land there). An address is a
question (`/?q=...`) or a place (`/explore/shots`), never both. *Leaders* is
tables: standings, the scoring race and any stat ranked.

**Shot comparison** (`engine/shots.py` `compare`, `/api/shot_compare`): any two
players since 1996-97, a season each or their careers. One line on the
difference, the shooting splits (attempts plainly, percentages and points per
shot colored for whoever is better), one court that switches between where
each shoots more and where each scores more per shot, and five zones with each
player's share of shots and points per shot. Typed questions ("Curry vs Klay
shooting 2015-16") answer with the same view. Shot charts are fetched once per
past season (this season once a day).

**Availability and usage.** "Haliburton injury history" / "how many games has
Embiid missed": this season's line, then games missed each season against his
team's schedule, the longest stretch out and whether he's out now (any reason,
from box scores), drawn as a block for every team game, played or missed, a
row per season (a whole season missed shows as a full row). "Luka usage and turnovers" / "Luka workload": usage rate,
turnovers a game and per play, minutes, with league ranks.

**Watching the stars** (`engine/marquee.py`): a hand-picked list of about 30
players and 14 teams most people follow, scanned every time the findings
rebuild (every 30 minutes) for anything newsworthy: a hot or cold last 10
games, a big change from last season, missed games, a long streak, a big swing
from last year. The biggest finds become the "What's going on with the stars"
story, each with the why (minutes, shots and efficiency for a player; what a
team does differently during a streak, or which factor changed from last year), and stories that pick a subject prefer these names when they qualify.

**Streaks** (`engine/streaks.py`): the exact chance of a run of k wins or
losses in n games for a team that wins a given share. "Are the Hornets winning
lately?" gives the last ten, the current streak, the season's longest runs
with how often a team that good has one, and the season as W/L blocks. The
Jordan story: his teams went 507 straight games (Nov 1990 to Nov 2001) without
losing three in a row inside a season, about a 1-in-89 chance for teams that
good; Curry's 500 (2013-2021) was rarer, about 1 in 7,500.

**Shooting, playmaking, injuries.** "Cooper Flagg shooting": this season's
splits against the league and last season, with his shot chart. "Cooper Flagg
playmaking": assists, turnovers, assists per turnover and per 36, league rank,
best passing nights. "Which teams have the biggest injury problems?": points a
game of each team's scorers (10+ a game) missing on average, and who is out now;
"Raptors injuries" for one team.

**Game pages.** The season series in words ("Pelicans lead the season series
3-1"), then each meeting this season: the score, what decided it (the winner's
two biggest edges among the four factors) and each side's top scorer, the
common thread across meetings, and the key to this game.

**Story tags.** Three: This season, Trends, History.

**Will a young shooter's jumper come around?** A story on the young player
(marquee names first) whose free throws most outrun his threes, Cooper Flagg
when written: for 308 players since 1998-99, three-point % in seasons 4-7 fit to
early three-point and free-throw % (FT% adds to the prediction), the closest
early profiles and what they became, and where this season's misses come from
(corner or above the break).

**Headline order.** Today's headlines rank by who they're about (marquee
players, then marquee teams, from engine/marquee.py), then by angle and how
many outlets ran them; fantasy and betting roundups go last.

**Dates.** "LeBron stats since Dec 25, 2018", "since 2018", "from March 2024 to
May 2024", "before 2010", "Luka stats since the trade" (his first game with
his current team): any player question takes a date range. Seasons can be
written "1990-1991"; old franchise names (Sonics, Bullets, Bobcats, New Jersey,
Vancouver) count; "50-point playoff games" counts playoff games; league-wide
advanced-stat lists ("highest usage rate") mean this season unless they say
ever, career or season.

**The nights they didn't**: how seldom the greats fell below their floor
(LeBron under 10 points, Wilt and Russell under 10 rebounds, Curry without a
three-point attempt): how many times, the longest run, the last time.

**Story order and photos.** The timeliest stories come first and the home page
shows four. A story without a photo gets its chart when the chart reads well at card size
(the story says so), otherwise a type banner with its key number ("3 of 1,083",
"Stephen Curry games without a three-point attempt"). An answer about a team or player a current story is about links
to it ("what are the Hornets good at?" -> the Hornets story).

**Team seasons.** A team and a season on their own ("cavs 2008-09", "2016
warriors", or just "warriors" for this season) give its record and rank, point
margin, playoff run (or "lost the Finals to…") and leading scorers. "Who has the
most 30-point games?" means this season unless it says ever / all-time / career. Stories whose subject changes (the breakouts leader, the team
paradox) take that subject's photo when there is one (`engine/images.py`,
keyed "story:subject"), credited and licensed from Wikimedia Commons.

**Breakouts** (`engine/breakout.py`): "Is Scottie Barnes breaking out?" splits a
scoring jump into more minutes, more shots per minute and more points per shot
(points a game = minutes × shots per minute × points per shot), with his last
ten games and biggest nights; "who's breaking out?" lists the league's biggest
jumps. A story ranks them, and a game card asks the breakout question for a
player up 5+ points a game on last season.

**Team factors in points** (`engine/team_profile.py` `point_values`): each of the
four factors worth so many points a game against an average team, both ends.
Team profile answers end with it, and a story picks the team best at one thing
and losing anyway ("Why can't the Hornets win when they rebound so well?").

**Tabs.** Ask is the home page. This season has the standings and leaders, power
rankings and award races. Explore has
stories, shot comparison, best primes, all-time leaders, how rare, young players and records ahead.
This season ranks this season only; career totals are under all-time leaders.
Older links (`#leaders`, `#explore/power`) open the same things in their new place.

**Team and star pages** (`engine/pages.py`, `/team/spurs`, `/player/victor-wembanyama`; the older `#team/SAS` links still open). A star has
made an All-Star or All-NBA team, or scores 18 a game this season. Searching just a name
("atlanta hawks", "jokic") opens the page, for any player; so do the names in the
standings, rankings, rosters and answers. The search box stays at the top.

**Ask next** (`engine/next_questions.py`). Every answer offers up to four follow-ups that
are true to ask now: "Lakers without Luka" only when he has missed games, "last 5 games"
only when a player is well above or below his average. No two are of the same kind. The
stat asked about leads to its league leaders. Every star and team named in an answer
links to its page. From
a game or headline card, the rest of its questions come first, then the next card's.
A power rankings or award question answers with that whole page under the search box.

**Power rankings** (`engine/playoff_model.py`, measured in `engine/power.py`). Results, a quality axis
from 17 team stats and a slow playoff rating that carries over between seasons, learned from past series.
Called blind, each postseason from the ones before it, it got 349 of 450 series since 1997, against 341 for the
model it replaced and 332 for the better record. It was picked from dozens tried on those series, so expect a bit less.
Teams too close to call share a tier. `engine/power_words.py` says in a sentence why each team is as high or low as
it is, from what moved its number most, and what each tier means, from the places it covers and how many share it. A new ranking comes out every Monday, from games through Sunday (it waits up to three
days for a late one), and is kept in `power_weeks`; the vertical slider beside the list goes back through the season's weeks.
Changing `VERSION` in the model ranks every week again. The table `power_log` keeps each week's order from this model, the last
one and the standings, for a fair comparison after the 2027 playoffs.

**Teams from every angle** (`engine/team_facts.py`). Any stat with its league rank, by
season or in a situation (home, road, close, overtime, back-to-backs, a month, against
winning teams or a conference); which team is best or worst at it, now or ever; streaks,
biggest nights and how rare they are; titles, Finals and playoff history; the fewest and most losses on the way to a title; a franchise's
own leaders; rosters, ages and last night's scores. Team pages show the same. The oldest
box scores are missing some rebounds and assists, so franchise leaders use season totals
where a player had one team that year.

**Box scores** (`engine/box.py`, `#box/<game id>`). Every game since 1946-47: live and the
last few days' from ESPN with quarters, starters and who sat out, older ones from the
games table. A live one is asked for at most every 15 seconds, a finished one once. The
daily job saves the extras (`game_extras`) for games from December 2026 on. Finished games
stay on the home page for two days; team and player pages link to the rest.

**Never a different question.** When the parser skips a word that matters ("in the 4th
quarter"), the answer says what we don't have and offers the question without it.

**Live standings.** On the This season tab, a team playing now shows its score and
the quarter by its name, refreshed every 15 seconds; game cards show the
quarter, not the clock. Standings count finished games only.

**Headline questions** fit the story: an injury asks for the player's injury
history (then his season); a return, his last games and the history; a feature
reads its angle from the headline ("dominance is historic -- but dangerous":
usage and turnovers; health words: injury history; shooting words: his
shooting); a team on a run, what it's good at. Checks keep misreadings out: a
headline that names no player gives the team's numbers, not anyone's line
("Hornets hit 23 3-pointers"), and no stat can beat its single-game record.

**How rare?** A stat line in (points, rebounds, assists, threes, steals,
blocks), the rarity question out, answered on Ask in plain words: this season,
how many times before and by whom, the last time, and what the same standout
night looked like in other decades.

**Findings** are the Stories in Explore (the newest also leads the home page's Explore row): evergreen questions answered
from the data, each with a chart, a button to ask it, and a short article
("Read the story", also linkable as `#story/<id>`) that walks from the most
basic statistic to the most telling one in bite-size sections with charts.

"Are NBA stars getting older?" (also the answer to "Are superstars older now
than earlier?", needs `venv/bin/python seed.py --awards` once, ~50 minutes)
finds the average and median age of All-NBA players and All-Stars ordinary for
any era, the upper quartile high but not a record, and the far end at records:
the share of All-NBA picks aged 35+ and the 90th percentile age. It then
compares that with the whole league, weighted by minutes, which is younger than
in decades (`engine/ages.py`). The league-wide part needs birthdates for nearly
every player; load them without one NBA.com request per player from
`common_player_info.csv` in [Wyatt Walsh's NBA Database on
Kaggle](https://www.kaggle.com/datasets/wyattowalsh/basketball), plus ESPN's
rosters for recent players:

    venv/bin/python seed.py --bios path/to/common_player_info.csv
    venv/bin/python seed.py --bios-espn

The 40-point story is about who scores them, not how many: since the merger,
how many different players and teams had one each season and the top three
scorers' share of them (about twice as many players lately, the top three's
share halved, win rate unchanged, and the share by players who weren't All-Stars at the time unchanged too). The other findings track how often
20-rebound and 8-three games happen: raw counts, then scaled to today's league size, by decade, who is doing
it, and this season's pace. The 20-rebound story starts at the ABA merger
(1976-77: one league, the same box-score stats) and explains why they faded,
counting games at a 20-rebounds-per-36-minutes pace in 27+ minutes, which takes
falling minutes out of it: about four-fifths of the drop since the late 1970s,
and all of it since the 2000s (`engine/rebounding.py`).

Nothing on the home page or the Explore tab is computed while a visitor
waits. The server builds findings, headlines and projections in the
background at startup, saves them in `cache/`, serves the latest copy at once
(about 3 ms), and rebuilds each shortly before it goes stale: findings every
30 minutes, headlines every 15, projections daily. A restarted server serves
the saved copies immediately; only a brand-new checkout waits once for the
first build (`engine/snapshots.py`; `--no-warm` turns it off).

Headlines on the cards are trimmed to about 70 characters (no "Sources:"
prefix, quote tails, asides or final scores; trade stories use the deal
itself: "Nuggets trade Gordon, Nnaji to Clippers for Hachimura, Jones Jr.,
Dunn"); the full title is the link's tooltip, and each question shows on one
card only, so a trade three outlets report is one card.

**Today's headlines, as questions** come from ESPN, The Athletic, CBS Sports
and Yahoo Sports (public news API and RSS feeds, stories from the last day and a
half; `FEEDS` in `engine/discourse.py`). Each card shows its outlet and links to
the story; the row mixes outlets, at most four cards from one before the rest.
Bleacher Report isn't included: it has no public feed and blocks automated
requests. With Reddit credentials set, r/nba is used instead.

Each finding has a photo from Wikimedia Commons (`web/img/`, credits in
`engine/images.py`), shown with its caption, author, license and source link.
Only public-domain or Creative Commons files are used; NBA game photography
from Getty, NBAE or ESPN isn't licensed for reuse.

**Team background** (`engine/team_profile.py`): each team's four factors on
both ends and three-point shooting, game by game this season; where it ranks
(strengths: top 6, struggles: bottom 6), its record when it wins or loses each
battle in a game, and what its losses come down to: like most teams, usually
shooting, plus whatever matters more for it than for the league ("Rebounding
matters more for them: 4-7 when they win the glass, 1-15 when they don't") and
what hasn't hurt it ("they're 12-2 even when they lose the glass"). Asked
directly ("what do the Lakers struggle with?", "why do the Bucks lose?"), and
used in the game previews' edge line, the key-stats answers and the trade
breakdowns (each weak spot says the team's record when it loses that battle).

**Trades.** Every headline refresh (every 15 minutes) reads trade reports from
the news in the shapes they're written in: "the Nuggets are trading A and a
2031 first to the Clippers for B and C"; "the Kings get A; the Lakers get B and
a second; the Nuggets get C"; "the Lakers are sending A to the Kings, the Kings
are sending B to the Nuggets ..."; "a three-team trade sending A to
Sacramento, B to Los Angeles and C to Denver" (cities work; "Los Angeles" is
whichever LA team the report names). Any number of teams. A deal is a list of moves (player, from, to) and picks.
Reports of the same trade (two teams in common and a shared player) merge into
one deal: every player and pick any report names, a player the reports send to
different places dropped until it's clear, the reports listed. Bare surnames
are matched against the trade teams' rosters, so a report still reads after
NBA.com has moved the players. Each deal's breakdown is built when it's first
seen or changes (`trade_deals`), so "Grade the Aaron Gordon trade" opens at
once: what each team gets (the best player, rotation minutes, value over
replacement, picks), the main players straight up in a two-team deal, and each
team's weak spots this season (four factors and three-point shooting, ranked)
with whether its incoming players help there. Value is Basketball-Reference's
BPM and VORP over this season and last; picks aren't valued
(`engine/trades.py`).

**Projections: this season.** The tab leads with young players (no game odds,
no projected standings): this season's best players 22 and under (or rookies)
against everyone who played at the same age over as many seasons. The closest
dozen by points, rebounds, assists and minutes a game are re-ranked toward
players who became All-Stars, All-NBA or MVPs, and the top three are kept. A
carousel shows one player per slide, switching between his three comparisons:
the line through the same number of seasons; this season's shooting against
the comparison's same season (FGA, 3PA, FTA; FG%, 3P%, FT%, true shooting, from
game logs); where each shoots on the court (a two-color hex map and five zones,
from 1996-97 on; this season's chart is fetched weekly, old ones once); and how
the comparison's career went. Single-season record chases (none likely most
years) sit collapsed at the bottom (`engine/contemporary.py`).

**Best three-year primes** (Explore tab, `engine/primes.py`): every star's
seasons (an All-NBA pick, a top-five MVP finish or three All-Star games) scored
in four groups, and each player's best three straight seasons ranked:
team (championship, Finals MVP), honors (MVP 1st/2nd/3rd, Defensive Player
of the Year, All-NBA and
All-Defensive teams, All-Star, scoring title), numbers (points, rebounds,
assists, steals, blocks, PER, Win Shares, BPM, each counted per standard
deviation above that season's average starter, so every era is measured
against its own league) and records (team's win % above .500, playoff wins). By default a player
can appear more than once, for stretches that share no season (Jordan's first and
second three-peats both make the top two); a switch (off by default) limits it to each player's best.
Four preset formulas (Balanced, Rings first, Honors, Numbers only), every
weight editable, any season range (From/To, or era shortcuts) and a stretch of
2 to 5 seasons. Built from the Basketball-Reference zip on
each `seed.py --advanced` run, plus stored titles, Finals MVPs and playoff
games; the page does the math, so changing a weight re-ranks at once.

**Leaders tab.** East and West standings (record, games back, last 10,
streak, average point differential; lines under 6th and 10th for the playoff
and play-in spots) and the scoring race at the top; below, one leaderboard for
any stat: players or teams, this season or career, per game or totals, picked
from a searchable list ("offensive rebounds", "plus-minus", "point
differential", "true shooting", PER, Win Shares...). Per-game boards need half
the season's games (400 for careers); percentages need minimum attempts; each
board says its rule (`engine/leaders.py`). Leaderboard answers in search name
the next three and link to the full board.

**Next games.** The home page shows the next two days' games with each
franchise's logo and its questions right on the card.
Every question is a normal query.
The first names the one thing to watch ("Hawks offensive rebounding vs the
Nuggets"): of Dean Oliver's four factors (shooting, ball security, offensive
rebounding, free throws), the one where one team's offense outranks the
other's defense and that battle decides games for these two teams: rank gap ×
how much winning it lifts their win % (the team with the edge counts double
and has to gain at least 12 points; small samples lean on the league). The
game's edge line says it with the team's record both ways, e.g. "10-1 when they
out-shoot opponents, 4-9 when they don't". Then
the star matchups head to head, each star's record against the other team,
recent form. This season's meetings show as W/L chips by the team names.
Player questions are only about stars: a recent enough honor (an MVP in the
last 6 seasons, All-NBA 1st team in the last 5, 2nd in the last 4, 3rd in the
last 3, or two All-Star picks in the last 3) or 24+ points a game this season (a team with neither gets team questions), led by
this season's scoring plus 1.5 per career All-NBA team. Questions are only
shown if the parser reads them as intended. The schedule is
one nba_api call a day (ScheduleLeagueV2); logos are NBA.com's SVGs,
downloaded once into `web/img/teams/` (`engine/schedule.py`,
`engine/preview.py`). Cards are precomputed hourly like the rest of the page.
The row sits above the search bar; live games come first with the score and
clock, then games still to come, then finals. Each card shows one of its
questions at a time; every 10 seconds all cards move to their next one together (held while hovered
or focused; still for people who ask for reduced motion; dots pick one). Scores come from ESPN's public
scoreboard (NBA.com's refuses scripted requests): one request covers every
game, cached on the server for 10 seconds while a game is on and otherwise 5
minutes or until the next tip-off, fetched only when someone has the page open.
The page asks every 15 seconds while a game is live; left open earlier in the
day, it waits for the next tip-off and starts by itself (`engine/live.py`).

**Advanced stats.** Regular-season PER, true shooting, usage, Win Shares,
BPM and VORP are Basketball-Reference's numbers, from Sumitro Datta's [NBA
Stats (1947-present)](https://www.kaggle.com/datasets/sumitrodatta/nba-aba-baa-stats)
on Kaggle (`venv/bin/python seed.py --advanced bballref.zip`; `engine/advanced.py`).
All-time season lists rank seasons with about 1,500+ minutes and leave out the
unfinished season; this season's numbers are as of the download. That dataset
has no playoffs, so **playoff campaigns** are computed here from every playoff
box score since 1946-47 (`venv/bin/python seed.py --playoffs`, ~80 calls once;
`engine/playoffs.py`): PER from Hollinger's published formula, scaled so each
year's playoff average is 15 (within about a point of Basketball-Reference's
playoff PER), plus true shooting and Game Score (`engine/playoff_stats.py`).
"Best playoff campaigns" ranks players on teams that reached the conference
finals or later, 8+ games at 25+ minutes, from 1977-78, when turnovers were
first counted. Each run says how it ended.

**Defense** combines the box score (steals, blocks, defensive rebounds a
game), Basketball-Reference's defensive Win Shares and defensive Box
Plus/Minus, and DPOY and All-Defensive honors for a player; the best defenders
this season or in any season rank by defensive Box Plus/Minus (from 1973-74,
when steals and blocks were first counted), all-time by career defensive Win
Shares; a team's defense is points allowed per 100 possessions and the four
factors on defense, each ranked 1-30.

**Shooting comparisons** ("Curry vs Klay shooting") put both players on the
same court twice: where each shoots more (each hex colored by who takes a
bigger share of his own shots there) and where each scores more per shot (only
spots where both took enough shots, on bigger hexes), in blue and gold, a pair
that passes color-blind checks; hovering a hex reads out both players' numbers.
The text names the spots ("the right corner three", "the left baseline
mid-range"). Without a season it's each career since 1996-97: one NBA.com
request per season the first time (about 30 for Curry and Klay), kept after
(`engine/shots.py`).

**Players at the same age** ("Wemby vs Wilt at the same age", "Curry vs
LeBron at 36", "LeBron vs Kobe championships at 25"): "at 36" is the year each
was 36, birthday to birthday; "by / through 36" is everything up to then; with
no age, it's everything up to the youngest one's current age. Honors at an age
("championships at 25") count what each had won by then. Championships, MVPs, Finals MVPs, All-NBA teams and All-Star selections show as one aligned line per player
(All-Defensive teams and Defensive Player of the Year too, when every player
compared has an All-Defensive selection or the question asks) ("Jordan vs LeBron MVPs at 30"; awards from nba_api's PlayerAwards, refreshed
at most daily for active players when asked). When one of them hadn't debuted yet (Wilt started at 23), the answer
compares their Nth seasons instead. Headlines that measure a current player
against a retired one ("nearing Wilt territory") ask this question, but only
when the two careers didn't overlap. Champions come from each season's last
playoff game: Kaggle's `game.csv` where it has the season, nba_api for the rest
(`venv/bin/python seed.py --champions`, about 13 calls once; `engine/champions.py`).
A player counts as a champion if he finished that regular season with the
winning team.

**Head coaches** (needs `venv/bin/python seed.py --coaches` once, after
`--teams`): a coach's record ("What is Gregg Popovich's record?"), career
leaders ("winningest coach", "best winning percentage among active coaches",
by team), the longest tenures, head to head ("Phil Jackson vs Popovich as
coaches"), whether mid-season firings work, and which new coaches changed
their teams most. Each franchise's "List of … head coaches" page on Wikipedia
(text under CC BY-SA 4.0, cached in `wiki_pages`) gives every coach's term and
record; `engine/coaches.py` lines those stints up with the game results by
finding the run of games that matches each listed W-L inside its listed years
(about 97% of coach-games match exactly; the rest fill the gaps). The firing
and new-coach answers compare against teams that didn't change coaches, since
bad teams tend to improve anyway (`engine/coach_stats.py`).

The **Projections** tab (`#projections`) collects long-run questions, each a
model checked against history and explained step by step:

- **Coming up this season**: all-time milestones active players should reach
  before the regular season ends ("Kevin Durant passes Kobe Bryant for 4th in
  career points, around Feb 1"), from the daily all-time board and each
  player's pace so far, games missed included (`engine/upcoming.py`); and
  head coaches passing others in career wins or reaching each 100th win.
- **Careers**: when someone passes the points, assists, rebounds, steals, blocks
  and threes records (`engine/record_horizon.py`).
- **Seasons**: a team beating 73-9, going 82-0, going 0-82, or finishing worse
  than 9-73, from a simulated league calibrated on the last 20 seasons of
  results (`engine/team_seasons.py`, needs `venv/bin/python seed.py --teams`);
  and another 50-point scoring average.
- **Nights**: another 100-point game (`engine/rare_events.py`: a tail fit on
  today's league, with the window and cutoff chosen by back-test).

Results are cached for the day in `projections_cache`. The same questions work
in the search box ("When will a team beat 73-9?").

Record answers ("How many years until the assists record is broken?", "What
are the odds Wemby beats LeBron's record?") include a **How we got this**
panel: the model's steps, filled in with that question's own numbers.

**When will a record fall?** "How many years until the assists record is
broken?" asks when anyone breaks it, not whether today's challengers can
(that's "Will anyone beat Curry's 3-point record?"). It needs every player's
season totals (`venv/bin/python seed.py --careers`, ~3 minutes once). The model
(`engine/record_horizon.py`):
- puts every career in today's terms, scaling each season by the league's rate
  of the stat then vs the last three seasons;
- fits the upper tail of finished careers (debuts 1970 to 20 years ago) to get
  the chance one new player ends above the record, times the ~100 players who
  debut each year;
- projects active players from finished careers with a similar total at the
  same point;
- simulates 4,000 futures for the first year someone passes the mark.

The answer gives the median year, an 80% range, the chance by 2035, 2040 and
2050, and a chart of the chance the record has fallen by each year. Today:
assists around 2053 (13 to 63 years), points around 2059, threes much sooner
but loosely (three-point rates are still rising), rebounds probably not this
century. It assumes the league keeps producing the stat at today's rate.

**Shot value** compares a player's points per shot with what a league-average
shooter scores from the same zones that season (shot charts from 1996-97 on,
a day or two behind). It's location only: defender distance, coverage and
shot difficulty aren't public per shot, so the season's tracking splits
(FG% with a defender within 2 feet, with 4-0 seconds on the shot clock) are
added as context for turnarounds, fadeaways, step-backs, pull-ups and
end-of-game shots instead of being folded into one number. A dunk's
baseline is every shot at the rim, so dunks look far above "expected".
Player headshots are blank for now, until there are photos we're licensed to show (`SHOW_HEADSHOTS` in `web/index.html`). In the web app the answer comes with a half-court shot chart: shots binned
into hexes, sized by how often he shoots there and colored by points per shot
against a league-average shooter (blue below, red above). A hex holds a few
shots, so its color is pulled toward his figure for that zone rather than
swinging on one make.

Averages can also be split: two seasons ("this season vs last season",
"compared to last year") or home vs away.
