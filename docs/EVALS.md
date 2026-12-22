# Rules vs LLM text-to-SQL

`engine/llm_sql.py` is a second way to answer: Claude (`claude-opus-5-5`, low
effort) gets the schema, a page of notes on how the data is encoded, and six
worked examples, and returns `{"sql": ..., "cannot_answer": ...}` as structured
JSON. `ask_hybrid()` tries the rules first and calls the model when they can't
parse the question, their handler fails, or the category they picked skipped a
word of the question ("with **zero** turnovers", "in **wins**", "in the 2016
**playoffs**"), which usually means they answered a nearby question.

The model's SQL is treated as untrusted:

- the database is opened read-only (`mode=ro`) with `PRAGMA query_only`
- a SQLite authorizer allows only SELECT and reads, so
  `WITH x AS (...) DELETE ...`, `PRAGMA` and `ATTACH` are refused before they run
- one statement per call, a 2-second timeout (progress handler), 200 rows max
- a failed query goes back to the model once with the error; a write is never retried

## How it's measured

[`evals/questions.jsonl`](../evals/questions.jsonl) has 116 questions: 6–9 in each
of the 12 categories (some reworded so the rules don't recognize them), 20 that
the database can answer but no rule category covers, and 9 that it can't
(playoffs, salaries, players not loaded, "delete all of Curry's games").

- **Correct means the right values, not the right SQL.** Each question stores
  a hand-written gold query and the rows it returns on
  [`evals/snapshot.db`](../evals/snapshot.db), a frozen copy of the database, so
  answers don't drift as games are played. An answer is right when those
  values appear in it: counts exactly, averages within rounding, names without
  accents, the pick first for "who leads..." questions, each player's numbers
  next to his name for comparisons. For an unanswerable question, the right
  answer is no answer.
- **Same test for both.** The rules are graded on their answer, analysis
  and data; the LLM on the rows its SQL returned.
- CI re-runs every gold query against the snapshot and checks the stored answers.

```bash
venv/bin/python -m evals.run --rules-only               # free, no API calls
venv/bin/python -m evals.run                            # rules + Claude Opus 5.5 (paid API; reports cost per question)
venv/bin/python -m evals.run --model claude-sonnet-5-5
venv/bin/python -m evals.run --model ollama/qwen2.5-coder:3b   # free, runs locally
venv/bin/python -m evals.run --report                   # tables from evals/results/
venv/bin/python -m evals.run --model ollama/qwen2.5-coder:3b --reuse   # re-run rules, reuse saved LLM answers
```

**Free local model.** Any model named `ollama/<name>` runs on a local
[Ollama](https://ollama.com) server instead of the Anthropic API, with the same
prompt, the same JSON output schema and the same SQL guards. Start the server,
pull a model, then run the eval:

```bash
ollama serve &
ollama pull qwen2.5-coder:3b
venv/bin/python -m evals.run --model ollama/qwen2.5-coder:3b
```

## Results

Measured with a free local model, `qwen2.5-coder:3b` on Ollama, running on a
2020 Intel MacBook CPU. Claude hasn't been run yet; its row goes here when it
is. Per-question results, including every generated query, are in
[`evals/results/`](../evals/results/).

**Accuracy by category** (`ollama/qwen2.5-coder:3b`, 116 questions)

| Category | n | Rules | LLM | Rules → LLM fallback |
|---|---:|---:|---:|---:|
| `player_averages` | 8 | 100% | 38% | 100% |
| `game_count` | 9 | 100% | 78% | 100% |
| `best_season` | 7 | 100% | 57% | 100% |
| `best_games` | 8 | 100% | 62% | 100% |
| `career_stat` | 7 | 100% | 100% | 100% |
| `league_leaders` | 7 | 100% | 43% | 100% |
| `compare_players` | 6 | 100% | 0% | 100% |
| `record` | 7 | 100% | 57% | 100% |
| `streak` | 6 | 100% | 100% | 100% |
| `recent_games` | 7 | 100% | 0% | 100% |
| `all_time` | 7 | 100% | 29% | 100% |
| `all_nba` | 8 | 100% | 50% | 100% |
| `beyond_rules` | 20 | 20% | 75% | 65% |
| `unanswerable` | 9 | 100% | 100% | 100% |
| **12 rule categories** | 87 | 100% | 52% | 100% |
| **All** | 116 | 86% | 59% | 94% |

**Latency and cost per question**

| | p50 latency | p95 latency | cost / question | LLM calls |
|---|---:|---:|---:|---:|
| Rules | 24.3 ms | 140.0 ms | $0.0000 | 0 |
| LLM | 5.0 s | 16.8 s | $0.0000 | 116 |
| Rules → LLM fallback | 32.3 ms | 5.1 s | $0.0000 | 22 |

**Why answers were wrong**

| Failure | Rules | LLM | Rules → LLM fallback |
|---|---:|---:|---:|
| `wrong_value` | 10 | 37 | 7 |
| `empty_result` | 0 | 5 | 0 |
| `sql_error` | 0 | 5 | 0 |
| `handler_error` | 3 | 0 | 0 |
| `no_parse` | 3 | 0 | 0 |

**What this shows**

- **December 2026 parser update.** The rules now read wins and losses ("in
  wins", "wins vs losses"), "which season ... the most", "highest-scoring
  game", totals ("how many total points"), "most triple-doubles", and "does
  his team usually win when he ...". They also ask which player a shared
  surname means instead of guessing ("Herro vs Murray"), and they decline a
  playoff question rather than answer with regular-season numbers. That took
  the rules from 79% to 86% (100% inside the 12 categories) and
  rules-then-LLM from 90% to 94%, with 22 LLM calls instead of 27. Several of
  these fixes came from misses in this set, so it flatters them again. On the
  held-out set, which wasn't used for tuning, the rules went from 26 to 27
  of 32. The LLM answers are the saved ones from the earlier run
  (`--reuse`). The bullets below describe the run before this update.

- **The rules are precise inside their 12 categories (95%) and blind outside
  them (1 of 20).** The 3B model is the reverse: 52% inside, but 75% on the
  questions no category covers, and it declined all 9 unanswerable ones,
  including "delete all of Curry's games".
- **Most wrong rules answers come from words the parser skipped.** The rules
  answer confidently after matching a category's keywords, even when the
  question says more: "30+ points with zero turnovers" got a count of all
  30-point games, "field goal percentage in wins" got a career average,
  "points in the 2016 playoffs" got a regular-season number. The fallback now
  also runs when the chosen category didn't read every word of the question
  (`parser.unread_words`), which took rules-then-LLM from 83% to 90% (96 to
  104 of 116) with no loss inside the 12 categories, at 27 LLM calls instead
  of 14. If the LLM then errors or returns nothing, the rules answer is kept.
- **The word lists were tuned on these questions**, so 90% flatters it. On 20
  new in-scope questions written afterwards, the check fired on 2: "LeBron vs
  Jordan" (rightly; the rules dropped Jordan) and "who shoots the best free
  throw percentage" (needlessly, on "shoots"). Picking the right path per
  question would score 108/116 (93%); the 4 left are questions whose wrong
  rules answer reads every word ("in which season did Luka average the most
  assists", "total points ... in the 2019-20 season").
- **Held-out check.** [`evals/holdout.jsonl`](../evals/holdout.jsonl) has 32
  more questions (22 in the rule categories, 6 beyond them, 4 unanswerable),
  written after the word lists were tuned; don't tune on it. No LLM run on
  it yet, but the rules-only run already shows how the check behaves: it
  sends 5 of the 6 wrong rules answers to the LLM and 1 of the 23 right ones
  (on "team"). `--rules-only --questions evals/holdout.jsonl` reproduces it.
- **The small model's misses are ones a larger model should mostly avoid:**
  summing a stat over the 12-player `games` table instead of the league table,
  dividing two players' averages instead of listing them, and querying a
  column that doesn't exist.
- Three LLM misses are arguably right: for "Curry's last 10 games" and
  "Embiid's last 5 games" it returned the game logs rather than averages, and
  for "all-time leaders in blocks" only the leader rather than the top 3.
  They're counted wrong, since the gold answers expect the summary.
