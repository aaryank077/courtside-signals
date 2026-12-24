# Development

## Loading data

Every player's game log since 1946-47 is loaded in bulk
(`venv/bin/python seed.py --gamelogs`, a few minutes once: one LeagueGameLog call
per season), so no question ever waits on nba_api. The server refreshes the
current season for everyone once a day in the background (one call), and career
totals are summed from the same logs (`engine/gamelogs.py`). Without the bulk
load, the first question about a player fetches his career on demand
(10–30 seconds).

## Project layout

| Path | What it is |
|---|---|
| `server.py`, `web/index.html` | local web app and its JSON API (`/api/ask?q=...`) |
| `ask.py` | terminal interface |
| `engine/parser.py` | question → category + params |
| `engine/vocab.py` | team names, stat synonyms, player nicknames, `CURRENT_SEASON` |
| `engine/handlers.py` | one handler per question category |
| `engine/history.py` | league-wide notable games and per-season league averages since 1946-47 |
| `engine/shots.py` | shot charts, league zone averages and tracking splits; points per shot vs a league baseline |
| `engine/headlines.py`, `engine/discourse.py` | headlines → typed frame (Claude or rules) → question templates → parse gate; trending questions |
| `engine/awards.py`, `engine/findings.py` | award winners, top-10 scorers and ages; the home-page findings |
| `engine/careers.py`, `engine/record_horizon.py` | every player's season totals and heights; when anyone breaks a career record |
| `engine/fetch.py` | on-demand nba_api fetching and daily refresh |
| `update.py`, `engine/refresh.py`, `engine/boxscores.py` | the daily update: NBA.com, or ESPN's box scores on cloud servers |
| `engine/prepared.py` | answers worked out ahead by the daily job, and recent ones kept in memory |
| `engine/memory.py` | staying inside a small server's memory limit |
| `engine/dbsync.py` | publishing the database, and a server downloading and swapping in new ones (docs/DEPLOY.md) |
| `engine/allnba.py`, `all-nba.csv` | All-NBA selections and player birthdates/career spans |
| `seed.py`, `schema.py` | optional pre-loading; database path and `games` table |
| `engine/llm_sql.py` | LLM text-to-SQL: prompt, read-only SQL runner, rules-first `ask_hybrid` |
| `evals/questions.jsonl`, `evals/snapshot.db` | 116-question test set with gold SQL; frozen database it's scored on |
| `evals/run.py`, `evals/scoring.py`, `evals/results/` | eval runner, value-based grading, saved per-question results |
| `tests/test_parser.py` | parser and end-to-end answer tests |
| `tests/test_llm_sql.py` | read-only guards, mocked-model retries/fallback, grading, gold-SQL checks |
| `evals/headlines.jsonl`, `evals/headlines.py` | 50 labeled headlines and the framer eval |
| `tests/test_shots.py`, `tests/test_history.py`, `tests/test_headlines.py` | shot value, big-game history, headline pipeline (all offline) |
| `ARCHITECTURE.md` | current design and the planned discourse engine |

## Tests

```bash
venv/bin/python tests/test_parser.py
```

```bash
venv/bin/python tests/test_llm_sql.py
```

```bash
venv/bin/python tests/test_wording.py
venv/bin/python tests/test_shots.py
venv/bin/python tests/test_history.py
venv/bin/python tests/test_headlines.py
venv/bin/python tests/test_coaches.py
venv/bin/python tests/test_snapshots.py
venv/bin/python tests/test_ratelimit.py
venv/bin/python tests/test_discipline.py
venv/bin/python tests/test_popular.py
venv/bin/python tests/test_advanced.py
venv/bin/python tests/test_preview.py
venv/bin/python tests/test_deploy.py
venv/bin/python tests/test_prepared.py
```

Tests never call nba_api (`COURTSIDE_OFFLINE=1`) or the Anthropic API (the
model is a fake client), so they're fast and run offline. The parser's answer
checks need a seeded `courtside.db`; the LLM and eval tests use the committed
`evals/snapshot.db`.

## Teaching it new words

When a question fails, it's usually a missing word. Add it to
`engine/vocab.py` (a team nickname, stat synonym or player nickname), then add
the question and its expected parse to `PARSE_CASES` in the tests.

When a question needs a new kind of answer, add a rule in `engine/parser.py`:

```python
@rule("my_category", words="the words this rule reads")
def _my_category(q):
    """What it answers: "an example question"."""
    if not (q.one_player() and q.has(r"\bsome phrase\b")):
        return None
    return q.filters({"player": q.player})
```

Put it where it belongs in the file: rules are tried top to bottom and the
first that returns params wins. Add a handler with the same name to `HANDLERS`
in `engine/handlers.py`, and the question to `PARSE_CASES`.

A handler returns `answer`, one short sentence with just the stat asked for, and
`analysis`, a list of short sentences of context the page shows under the table.
No numbers in parentheses, and the current season is "this season";
`tests/test_wording.py` checks both.

When a new season starts, change `CURRENT_SEASON` in `engine/vocab.py`.

## Limits

- Record-chase projections ("will anyone beat...?") only consider active players
  already in the all-time top 25, use their average over the last 3 full
  seasons, and assume they keep that pace.

- Mostly regular season: playoffs are covered by playoff-campaign questions, not by every category.
- League-wide game questions ("who has the most 40-point games?") only see
  players already in the database. Leaderboards use season totals for every
  player, so they're complete.
- Common words that are also last names ("Brown", "Green", "Young") need the
  player's full name.
- Triple-doubles are counted as 10+ points, rebounds and assists, which misses
  rare ones built on steals or blocks.

**Rate limits** (`engine/ratelimit.py`, off until you set
`COURTSIDE_RATE_LIMIT=1`, e.g. when deploying): each visitor gets 20 questions a minute
and 500 a day; with an AI model set up, 25 AI-written queries a visitor a day and
300 in total, after which questions get rules-only answers. Change them with
`COURTSIDE_ASK_PER_MIN`, `COURTSIDE_ASK_PER_DAY`, `COURTSIDE_AI_PER_VISITOR_DAY`
and `COURTSIDE_AI_PER_DAY`. Behind a host's proxy, set `COURTSIDE_TRUST_PROXY`
to the header that proxy puts the visitor's address in (docs/DEPLOY.md).
