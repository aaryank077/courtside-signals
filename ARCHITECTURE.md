# Architecture

## Today

```
question ─► engine/parser.py ─► (category, params) ─► engine/handlers.py ─► SQL on courtside.db ─► answer + table
```

- **Data layer**: `courtside.db` (SQLite), filled on demand from nba_api, plus
  All-NBA selections from Basketball Reference (`all-nba.csv`). Game logs and
  career totals are fetched the first time a player is asked about; league
  stats refresh daily. Shot charts (with league FG% by zone) and season
  tracking splits are fetched per player-season by `engine/shots.py` when a
  shot-value question needs them. `engine/history.py` keeps every notable
  player-game since 1946-47 and per-season league averages (loaded once with
  `seed.py --history`, current season refreshed daily) for big-game questions.
- **Query engine**: a rule-based parser (word lists in `engine/vocab.py`)
  maps a question to a category and a params dict. Each category's rules are
  registered with `@rule(category, words=...)` in `engine/parser.py`: the
  rule's function reads a `Question` (players, teams, stats, numbers, season,
  filters) and returns params or passes, and its words are the ones it reads,
  which `unread_words` uses. `RULES` is tried in order and the first match
  wins. One handler per category (`HANDLERS` in `engine/handlers.py`) turns
  the params into SQL and returns `{answer, analysis, table, data}`: a one-line
  answer, and the context shown under the table. A test checks every rule has one. A surname several players share, with none far ahead in career
  points, gets a "which one?" answer instead of a guess.
- **Table cache** (`engine/frames.py`): questions that read whole tables
  (season totals, notable games, team games, coaches) keep them in memory per
  database file until the table's row count or last rowid changes.
- **LLM fallback** (`engine/llm_sql.py`): when the parser returns `unknown`, a
  handler fails, or the chosen category skipped words of the question
  (`parser.unread_words`), Claude writes one SELECT from the schema notes and examples.
  It runs on a read-only connection with an authorizer, a timeout and a row
  cap; a failed query is retried once with the error.
  The model is Claude by default; `ollama/<name>` runs a local model through
  Ollama with the same prompt, schema and guards.

```
question ─► parser ─► handler ─► answer
              │ unknown / handler error / skipped words
              ▼
           Claude ─► SQL ─► read-only SQLite (authorizer, 2 s, 200 rows) ─► rows
                     ▲                    │ error
                     └──── one retry ─────┘
```

- **Evaluation** (`evals/`): 116 questions with gold SQL, scored by result
  values against a frozen snapshot of the database, for rules alone, LLM alone
  and rules-then-LLM. Results and how to run it are in the README.
- **Frontend**: `server.py` serves `web/index.html` and a JSON API
  (`/api/ask?q=...`); `ask.py` is the terminal interface.

## Discourse engine

Reads fan discourse and turns it into answerable stat questions.

```
ESPN/Reddit ─► engine/discourse.py ─► questions ─► [query engine] ─► courtside.db ─► answer ─► [frontend]
```

- **Sources**: Reddit r/nba via PRAW (set `REDDIT_CLIENT_ID` + `REDDIT_CLIENT_SECRET`),
  falling back to the ESPN news API (no auth, always works).
- **Headlines → questions** (`engine/headlines.py`), in three stages so every
  question shown is answerable and the question types stay an editorial choice:
  1. *Frame*: each headline (plus its first sentence) is read into a typed frame:
     story kind (big game, season high, game-winner, debut, injury, return, team
     streak, preview, feature, fantasy, off-court, highlights), the players, the
     main player's stat line, the shot type for game-winners, any team streak.
     Claude does this when a key is set, through structured outputs
     (`FRAME_SCHEMA`, three few-shot examples, low effort); otherwise regex rules
     do it. Frames are cached by URL in `headline_frames`, so each headline costs
     at most one model call, and a rules frame is replaced once a model is
     available.
  2. *Templates* (`QUESTIONS_BY_KIND`): big games ask how rare the line is, now and
     in other eras, and how many such games the player has; game-winners ask what
     that shot type is usually worth for the player against a league-average
     shooter from the same spots. Kinds with no stat angle produce nothing.
  3. *Gate*: a question is kept only if the parser reads it as the category its
     template intends, with no skipped words.

  Why a frame and not "write questions from this headline": extraction is where a
  model beats regex (number words, nicknames, a coach vs a player, a shot
  described loosely), while free-written questions would often be ones the engine
  can't answer and would drift in kind. The model fills slots; code decides what
  to ask. Score a framer against 50 labeled headlines with
  `venv/bin/python -m evals.headlines [--model claude-opus-5-5]` (rules: 94% kind,
  94% main player, though the rules were written on these same headlines).
- **Theme detection** (`_THEMES` in `discourse.py`): pattern-based mapping of abstract
  discourse to answerable questions, e.g. "medical advances / longevity" →
  "Average career length of All-NBA players over time".
- **Ranking**: questions are grouped by text across posts; rarity and shot-value
  questions come first, then those raised by more posts.
- **Frontend**: one card per headline in `web/index.html`, showing the source,
  the headline and the questions it became, loaded async via `/api/signals`
  (cached 15 min in `server.py`).

## Failure logging

Questions the parser can't handle, and handler errors, are written to
`failed_queries.jsonl` (gitignored) with a timestamp, the category, the question as
asked, the params it became, and the handler's error message. Tests and evals write
to a temporary file instead. Review it to decide which words or
categories to add next:

```bash
cat failed_queries.jsonl | python3 -c "import sys,json; [print(json.loads(l).get('question')) for l in sys.stdin]"
```

## What's next

- Promote high-signal themes to the examples bar (currently static in `web/index.html`).
- Use `failed_queries.jsonl` to find the most common unparseable patterns and add
  categories or vocab entries for them.
- For Reddit: fetch top comments on the highest-scoring threads (pass
  `fetch_comments=True` to `fetch_signals`) for richer theme signal.
