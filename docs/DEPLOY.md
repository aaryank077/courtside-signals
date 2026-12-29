# Putting Courtside online

The site updates itself. Nothing runs at home after the first upload.

```
every night                                     every 20 minutes
GitHub Actions ─► ESPN box scores ─► database ─► GitHub release ─► website swaps it in
(update-data.yml)                    (update.py)  ("data")          (engine/dbsync.py)
```

Finished games don't wait for that. When someone is on the site and a game ends, the server
reads its box score from ESPN and adds it to its own copy (`engine/fresh.py`): standings, stats,
records, streaks, and team and player pages, usually within a minute of the final. It costs about three requests
to ESPN and a few seconds of processor per game, and nothing when nobody is there. A site that slept
through the night catches up on the first visit. Stories, power rankings, award races and
forecasts still come from the nightly job, which also picks up the league's corrections.

The daily job also answers about 3,100 questions ahead of time: everything
clickable on the home page and in the game previews, and six common questions about
every current player (`engine/prepared.py`). They add 2 MB to the download, and the
website only looks them up. Anything else is worked out when asked, one question at
a time, and kept until the stats change. After changing how answers read, run the
job again (step 3; by hand it always republishes), or the prepared ones keep the old wording until morning.

The job publishes two files: the full database, and `home.db.gz`, a few megabytes with
only the home page's results and the prepared answers. A site that has been asleep loads the
small one first, so the page and the common questions work while the database downloads.
Anything that needs the database waits for it and fills in by itself.

NBA.com refuses cloud servers, on both stats.nba.com and cdn.nba.com, so the
daily job reads ESPN (`engine/boxscores.py`). For the 2026-27 season through
Nov 15, the ESPN totals matched NBA.com's for all 471 players, with no
difference in points, assists, steals, blocks or made shots.

Shot charts come from ESPN's play-by-play too (`engine/shotcharts.py`): this season's
every day, and past seasons back to 2002-03 a few minutes a day until they're all in (90
minutes when the job is run by hand). The comparison tool only offers what's stored.

## First time (about 30 minutes)

1. **Merge this branch into `main`.** GitHub only runs scheduled jobs from there.
2. **Upload your database once**, from the computer that has `courtside.db`. It
   needs the [gh tool](https://cli.github.com), signed in with `gh auth login`:

   ```bash
   venv/bin/python update.py --publish
   ```

   Without gh: run `venv/bin/python update.py --pack courtside.db.gz`, then on
   GitHub create a release tagged `data` and attach that file.
   The release is public, like the repository. Visitors' questions are removed first.
3. **Test the daily job.** GitHub > Actions > Update data > Run workflow.
4. **Create the site** on one of the hosts below.
5. Open it on your phone, ask a question and check the "Data through" date. Then add the
   link to the README, the repository's website field and your resume.

## Hosts

**Render, free.** [render.com](https://render.com) > New > Blueprint > pick this
repository. `render.yaml` has every setting. A web service made by hand works too:
the server fills in the same settings itself when it's on Render. It sleeps after 15 minutes without
visitors, and the next one waits a minute or two while the page says it's waking up.
To remove the wait, change `plan: free` to a paid plan.
The free plan also has 512 MB of memory, 0.1 of a processor, 5 GB of outgoing
traffic a month and no lasting disk.

**Fly.io, pay for use.** Install `flyctl`, change `app` in `fly.toml` to a name of
your own, then `fly launch --copy-config`. It's suspended when idle and wakes in
seconds.

**Any small server with Docker.** Put these in a `.env` file next to
`compose.yaml`, run `docker compose up --build -d`, and put an HTTPS proxy such as
Caddy in front:

```
COURTSIDE_NO_NBA=1
COURTSIDE_RATE_LIMIT=1
COURTSIDE_TRUST_PROXY=X-Forwarded-For
COURTSIDE_DB_URL=https://github.com/aaryank077/courtside-signals/releases/download/data/courtside.db.gz
```

Leave `COURTSIDE_DB_URL` out and put `courtside.db` in `data/` instead, and the
server reads ESPN itself each morning, with no GitHub job.

## Settings

| Variable | What it does |
|---|---|
| `COURTSIDE_DB_URL` | download the database from here at startup, and check for a new one every 20 minutes (`COURTSIDE_DB_CHECK_MINUTES`) |
| `COURTSIDE_NO_NBA=1` | never call stats.nba.com. Headlines, live scores and ESPN box scores still work |
| `COURTSIDE_OFFLINE=1` | never call anything (tests). Also turns off live scores, so don't use it on a server |
| `COURTSIDE_RATE_LIMIT=1` | per-visitor and daily limits (docs/DEVELOPMENT.md) |
| `COURTSIDE_TRUST_PROXY` | the header the host's proxy puts the visitor's address in: `CF-Connecting-IP` on Render, `Fly-Client-IP` on Fly, `X-Forwarded-For` on Cloud Run or behind your own proxy (only its last address is used) |
| `COURTSIDE_MEMORY_MB` | the host's memory limit (512 on Render's free plan). Past half of it, tables kept in memory are dropped (`engine/memory.py`) |
| `COURTSIDE_WORKERS` | how many new questions are worked out at once. Unset, it's 1 when `COURTSIDE_MEMORY_MB` is set and 8 when it isn't. Each one can need about 200 MB |
| `COURTSIDE_DB`, `COURTSIDE_SITE_DB` | where the stats, and the visitors' questions, are kept |
| `COURTSIDE_DESK_PASSWORD` | turns on the editor's desk at `/desk` ([DESK.md](DESK.md)). Unset, there isn't one |
| `COURTSIDE_DESK_REPO`, `COURTSIDE_DESK_TOKEN` | the private repository the desk saves to, and a token that can write to it. Needed on any host without a disk |
| `COURTSIDE_EDITORIAL_REPO`, `COURTSIDE_EDITORIAL_TOKEN`, `DESK_API_KEY` | connect the private desk ([DESK.md](DESK.md)). Unset, nothing changes |
| `ANTHROPIC_API_KEY` | turns on AI answers. Start without it, and set a spending limit with the provider first |

## What still needs you

- **If GitHub pauses the job.** Scheduled jobs in a public repository stop after 60
  days without a commit. Any commit prevents it; to restart, use Actions > Update
  data > Enable workflow. The site shows "Newer games haven't been added yet" if data falls behind.
- **Once or twice a season, optional:** run `venv/bin/python update.py --pull
  --publish --force` at home. New players' official ids only come from NBA.com.
  Everything else updates without it. Move your old `courtside.db` aside first, so
  `--pull` starts from the published copy.
- **After the playoffs:** `seed.py --playoffs`, `--champions` and `--awards`, then
  `update.py --publish`. Playoff games aren't added daily.
- **Each October:** change `CURRENT_SEASON` in `engine/vocab.py`.
