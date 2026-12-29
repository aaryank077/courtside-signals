# Courtside

**Try it: [courtside-signals.cloud.run](https://courtside-signals.cloud.run)**

[![CI](https://github.com/aaryank077/courtside-signals/actions/workflows/ci.yml/badge.svg)](https://github.com/aaryank077/courtside-signals/actions/workflows/ci.yml)

Ask NBA stat questions in plain English. Courtside answers in a sentence, then
shows the chart and table behind it.

![Courtside home page: today's games, the question box, headlines turned into questions, and stories](docs/screenshots/home.png)

It reads your question with fast local rules first. When the rules can't
answer, Claude can optionally write one read-only SQL query instead. Data
comes from the free [nba_api](https://github.com/swar/nba_api), covers every
game since 1946-47, and is stored in SQLite.

## What you can ask

| | Try asking |
|---|---|
| **Players** | Jokić rebounds against the Celtics · Giannis free throw percentage this season vs last season · How has Wembanyama played lately? |
| **Big nights** | How rare is a 46-point, 15-rebound game? · Who has the most 40-point games this season? · Jokić's longest triple-double streak |
| **Comparisons** | LeBron vs Kobe championships at 25 · Wemby vs Wilt at the same age · Curry vs Klay shooting |
| **Shooting** | Curry points per shot from the corner three · Where does Randle score best? · Cooper Flagg shooting |
| **Records** | Will anyone beat Curry's 3-point record? · How many years until the assists record is broken? · Where does LeBron rank all-time in assists? |
| **Teams** | Lakers vs Celtics all-time record · What do the Lakers struggle with? · Best regular-season record ever |
| **This season** | Is Scottie Barnes breaking out? · Who leads the league in assists? · Most technical fouls this season |
| **History** | Best playoff runs by true shooting · Best defensive seasons ever · Are superstars older now than they used to be? |
| **Coaches & trades** | Phil Jackson's record · Does firing a coach midseason help? · Who won the Hachimura trade? |

Most questions take filters: an opponent ("vs the Lakers"), a season ("2015-16",
"last season"), an age ("by 25"), dates ("since Dec 25") or home and away.
The full list of more than 35 question types is in [docs/FEATURES.md](docs/FEATURES.md).

## Screenshots

<table>
  <tr>
    <td width="50%"><img src="docs/screenshots/how-rare.png" alt="How rare is a 46-point, 15-rebound game: a season-by-season chart and the same night scaled to each decade"></td>
    <td width="50%"><img src="docs/screenshots/shot-comparison.png" alt="Curry vs Klay shooting: zone shares, points per shot and a hex shot chart"></td>
  </tr>
  <tr>
    <td><b>How rare was that night?</b> Every game since 1949-50, scaled to today's league size, plus what the same night looked like in other decades.</td>
    <td><b>Shot comparison.</b> Where two players shoot and how well, zone by zone, on one court.</td>
  </tr>
  <tr>
    <td><img src="docs/screenshots/record-horizon.png" alt="How many years until the assists record is broken: chance by year from simulated careers"></td>
    <td><img src="docs/screenshots/same-age.png" alt="LeBron vs Kobe at 25: honors and career totals through the same age"></td>
  </tr>
  <tr>
    <td><b>When will a record fall?</b> Simulated careers give the chance someone passes it by each year.</td>
    <td><b>Same age.</b> Two careers lined up birthday to birthday, with titles, MVPs and All-NBA teams.</td>
  </tr>
  <tr>
    <td><img src="docs/screenshots/breakout.png" alt="Is Scottie Barnes breaking out: this season vs last, and where the extra points come from"></td>
    <td><img src="docs/screenshots/leaders.png" alt="Leaders tab: conference standings and the scoring race"></td>
  </tr>
  <tr>
    <td><b>Breakouts.</b> Splits a scoring jump into more shots, more minutes and better shooting.</td>
    <td><b>Leaders.</b> Standings with live scores, the scoring race, and a ranking for any stat.</td>
  </tr>
</table>

## Quick start

```bash
python3 -m venv venv
venv/bin/pip install -r requirements.txt
```

```bash
venv/bin/python seed.py --gamelogs
```

```bash
venv/bin/python server.py
```

Then open http://localhost:8000. Loading the game logs takes a few minutes the
first time. Other data sets (All-NBA teams, league history, coaches, advanced
stats) load the same way and are listed in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

**Terminal:** you can also ask from the command line.

```bash
venv/bin/python ask.py "LeBron career high"
```

**Docker:** runs the same server at http://localhost:8090.

```bash
mkdir -p data && cp courtside.db data/
docker compose up --build -d
```

**LLM fallback (optional):** set `ANTHROPIC_API_KEY`, or point
`COURTSIDE_MODEL=ollama/<name>` at a local model. The page marks answers the
model wrote and shows the query it ran. Without either, Courtside uses the
rules only.

## How it works

```
question ─► parser ─► (category, params) ─► handler ─► SQL on courtside.db ─► answer + chart + table
              │ can't parse, or skipped a word
              ▼
           Claude ─► one SELECT ─► read-only SQLite (2 s, 200 rows) ─► rows
```

- **Parser** (`engine/parser.py`): finds players, teams, stats, numbers,
  seasons and ages, then picks a question type.
- **Handlers** (`engine/handlers.py`): one per question type. Each runs SQL
  and writes the answer.
- **LLM fallback** (`engine/llm_sql.py`): the model's SQL runs on a read-only
  connection that allows only SELECT, with a timeout and a row cap.
- **Headlines** (`engine/headlines.py`): reads today's NBA news and turns each
  story into questions the engine can answer.

[ARCHITECTURE.md](ARCHITECTURE.md) has the full design.

## How accurate is it?

Rules and LLM are scored on the same 116 questions. Each question is checked
against a hand-written gold answer on a frozen copy of the database.

| | Accuracy | Median time |
|---|---:|---:|
| Rules only | 86% | 24 ms |
| LLM only (`qwen2.5-coder:3b`, local) | 59% | 5.0 s |
| Rules, then LLM fallback | **94%** | 32 ms |

The rules get every question right inside the question types the set covers,
and 1 in 5 outside them. The fallback covers most of the rest. Some rules were
fixed using misses from this set, so on 32 held-out questions the rules score
84%. Method, per-category results and why
answers were wrong: [docs/EVALS.md](docs/EVALS.md).

## Power rankings: why the model looks like this

A new ranking comes out every Monday. It answers one question: **how strong would
this team be in the playoffs?** That isn't the same as who has played best so far,
which is why a champion at 16-16 can rank above a team with 22 wins.

**What goes in, and why**

| Piece | Why it's there |
|---|---|
| This season's results | Record, and scoring margin with blowouts capped, because winning by 40 says little more than winning by 15 |
| The team at full strength | How much better it is when its three best players all play |
| Recent honors | MVPs and All-NBA players tend to keep winning in April |
| A quality score | One number from 18 team measures: the direction in which teams differ most (PCA). It never sees who won a series, so it can't be fitted to luck |
| A playoff rating | A slow Elo rating that mostly survives the summer, so recent years still count. The idea and its settings are [Neil Paine's](https://neilpaine.substack.com/p/2026-27-nba-elo-forecast-and-player) |
| Season-ending injuries | A player who won't be back lowers his team by what teams have lost without players like him |
| Trust | When the last five postseasons were full of surprises, every gap between teams shrinks. The order doesn't change |

The weights are learned from who won past playoff series. Each past season is measured
on the same date as this one, because a record means less in December than in April.

**Why it isn't more complicated.** There are only about 630 playoff series since 1985 to learn
from, and they're noisy: a single game swings by about 13 points around the true gap between two
teams. Neural networks, random forests, boosted trees, style matchups, distance from past
champions, head-to-head results, rest and weights learned from 25,000 regular-season games were all
tried. None clearly beat this. One input was dropped even though it called three more series: in
December it counted *against* teams that did well against good opponents, which makes no basketball sense.

**How it was tested.** Every postseason since 1997 is called using only the seasons before it.

| Series called right | At the end of the season | In late December |
|---|---:|---:|
| Better scoring margin | 331 of 450 | 294 of 405 |
| Better record | 332 of 450 | 293 of 405 |
| Our earlier model, results and honors only | 340 of 450 | 301 of 405 |
| **This model** | **349 of 450** | **305 of 405** |

**What to doubt**

- Dozens of models were tried on these same series, so the best one looks a little better than it is.
- The playoffs have become harder to call: 110 of 150 over the last ten years.
- It's better at series than at champions. At the end of the season the champion was in its top three
  22 times in 30, against 23 for the better record.
- It can't see trades still to come, matchups, or who will be hurt in April.

So each week's ranking is saved next to the earlier model's and the standings', to compare after the 2027
playoffs, which none of them has seen. Teams too close to call share a tier, and each team gets a sentence
saying what put it there.

**When the editor disagrees.** A team can be moved by hand from the [desk](docs/DESK.md). The page then says so, with
the model's place and the reason. The weekly record above only ever keeps the model's own order.

The code: `engine/playoff_model.py` (the model), `engine/power.py` (measuring teams, testing and the weekly
ranking) and `engine/power_words.py` (the sentences and tiers).

## More

- [docs/FEATURES.md](docs/FEATURES.md): every question type and how each one gets its numbers
- [docs/EVALS.md](docs/EVALS.md): how rules and LLM are measured, with full results
- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md): loading data, project layout, tests, limits and rate limits
- [stories/README.md](stories/README.md): writing a story and scheduling when it appears
- [docs/DESK.md](docs/DESK.md): the editor's desk, for rankings, notes and questions of the week
- [docs/DEPLOY.md](docs/DEPLOY.md): putting it online, and how the live site updates itself
- [ARCHITECTURE.md](ARCHITECTURE.md): system design and the headline pipeline
