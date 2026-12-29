"""Update the database, and publish it for a server to pick up.

    python update.py              # add finished games to courtside.db
    python update.py --check      # can this machine reach the stats sites?
    python update.py --publish    # update, then upload to the GitHub release
    python update.py --publish --no-refresh   # upload courtside.db as it is
    python update.py --pack FILE  # update, then write the upload to FILE instead
    python update.py --shots 20   # also spend 20 minutes adding past seasons' shot charts
    python update.py --pull       # first download the published database if there's none here

.github/workflows/update-data.yml runs `--pull --publish` every day, so nothing
has to run at home after the first upload. Uploading uses the gh command line
tool (https://cli.github.com), signed in. See docs/DEPLOY.md.
"""

import os
import sqlite3
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from engine import dbsync, refresh
from schema import DB_PATH

TAG = "data"
ASSET = "courtside.db.gz"
DESK_ASSET = "desk-bundle.json.gz"
NOTES = "The stats database the website downloads. Updated by .github/workflows/update-data.yml."


def gh(*args, check=True):
    return subprocess.run(["gh", *args], check=check, capture_output=True, text=True)


def pull():
    """Fetch the published database when this machine has none."""
    if DB_PATH.exists() and DB_PATH.stat().st_size:
        return
    with tempfile.TemporaryDirectory(dir=DB_PATH.parent) as tmp:
        got = gh("release", "download", TAG, "--pattern", ASSET, "--dir", tmp, check=False)
        if got.returncode:
            sys.exit("There's no published database yet. Run this once on the computer that has "
                     f"courtside.db:\n    python update.py --publish\n\n{got.stderr.strip()}")
        new = Path(tmp) / "courtside.db"
        dbsync.download((Path(tmp) / ASSET).as_uri(), new)
        dbsync.install(new, DB_PATH)


def snapshots():
    """The home page's and Projections tab's results, computed here so the
    server doesn't have to."""
    previews = lambda: server._build_previews(days=server.PREVIEW_DAYS_SHIPPED)
    import server
    out = {}
    for name, build in (("findings", server._build_findings), ("projections", server._build_projections),
                        ("previews", previews),
                        ("signals", server._build_signals)):   # signals also stores new trades
        got = refresh._step(name, build)
        if got:
            out[name] = got
    out.update(refresh._step("the Leaders tab", server._first_screen) or {})
    # what moved each team, and the ranking as of last night: only the desk reads it (engine/desk_room.py)
    got = refresh._step("ranking causes", _causes)
    if got:
        out["power_now"] = got
    return out


def _causes():
    from engine import power
    with sqlite3.connect(DB_PATH, timeout=60) as conn:
        return power.explain(conn)


def desk_bundle(out, built):
    """What the private desk needs to know (engine/desk_bundle.py), or None: the
    site never waits on it, so a failure here is reported and passed over."""
    from engine import desk_bundle as B

    def make():
        with sqlite3.connect(DB_PATH, timeout=60) as conn:
            return B.write(out, B.build(conn, built))
    return refresh._step("the desk's bundle", make)


def answers(built):
    """Every answer the site expects to be asked for (engine/prepared.py)."""
    import server
    from engine import prepared
    with sqlite3.connect(DB_PATH, timeout=60) as conn:
        players = [r[0] for r in conn.execute("SELECT player_name FROM league_stats ORDER BY pts DESC")]
    wanted = prepared.questions(built.get("findings"), built.get("previews"), built.get("signals"), players)
    # "Lakers without Luka": what a headline about an injury asks
    from engine import headlines
    wanted += [q for q in map(headlines.without_question, players) if q and q not in wanted]
    # everything the "ask next" buttons can offer, so the next click is as quick
    from engine import next_questions
    with sqlite3.connect(DB_PATH, timeout=60) as conn:
        c = refresh._step("next questions", lambda: next_questions.context(conn, built.get("projections")))
    wanted += [q for q in (next_questions.everything(c) if c else []) if q not in wanted]
    # shares of the list in separate processes: one at a time takes about 5 minutes
    n = min(4, os.cpu_count() or 1)
    out = {}
    with ProcessPoolExecutor(n, mp_context=get_context("spawn")) as pool:
        for part in pool.map(_prepare, [wanted[i::n] for i in range(n)]):
            out.update(part)
    return out


def _prepare(wanted):
    import server
    from engine import prepared
    return prepared.build(wanted, lambda q: server.with_next(server.rules_json(q, server.ask(q))))


def shot_games():
    with sqlite3.connect(DB_PATH, timeout=60) as conn:
        try:
            return sum(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("shot_events", "clutch_games"))
        except sqlite3.Error:
            return 0


def published_today():
    """Whether the database here was already published since 5 a.m. Eastern.
    Previews and prepared answers are redone each day even when no games were played."""
    import server
    shipped = dbsync.shipped(DB_PATH)
    return "previews" in shipped and not server._new_day(shipped["previews"][1])


def upload(*paths):
    if gh("release", "view", TAG, check=False).returncode:
        gh("release", "create", TAG, "--title", "Stats database", "--notes", NOTES, "--latest=false")
    gh("release", "upload", TAG, *map(str, paths), "--clobber")


def main():
    args = sys.argv[1:]
    if "--check" in args:
        results = refresh.check()
        for name, result in results:
            print(f"{name}: {result}")
        # either one is enough for a daily update
        sys.exit(0 if any(r.startswith("ok") for _, r in results) else 1)
    if "--pull" in args:
        pull()
    if not DB_PATH.exists():
        sys.exit(f"No database at {DB_PATH}. Load one with seed.py first (README, Quick start).")

    if "--no-refresh" not in args:
        with sqlite3.connect(DB_PATH, timeout=60) as conn:
            result = refresh.run(conn)
            late = refresh.behind(conn)
        print(f"Source: {result['source'] or 'none reachable'}; {result['games']} player-games added; "
              f"data through {result['data_through']}.")
        if "--shots" in args:
            # past seasons' shot charts, a few minutes a day until they're all in
            from engine import shotcharts
            before = shot_games()
            with sqlite3.connect(DB_PATH, timeout=60) as conn:
                left = refresh._step("past shot charts", lambda: shotcharts.backfill(
                    conn, float(args[args.index("--shots") + 1])))
                from engine import clutch
                more = refresh._step("past clutch scoring", lambda: clutch.backfill(
                    conn, 0 if left else float(args[args.index("--shots") + 1])))
            print(f"Clutch scoring, seasons left: {', '.join(more or []) or 'none'}.")
            print(f"Shot charts: {shot_games() - before} games added; seasons left: {', '.join(left or []) or 'none'}.")
            result["games"] += shot_games() - before       # worth publishing
        if late:
            sys.exit("Finished games are missing, so nothing was published.")
        if result["source"] is None and "--publish" in args and "--force" not in args:
            print("No stats source answered. No game day is missing yet, so this isn't an error; "
                  "nothing was published.")
            return
        if result["games"] == 0 and "--publish" in args and "--force" not in args and "--pull" in args \
                and published_today():
            print("No new games; the published copy stays as it is.")
            return

    out = args[args.index("--pack") + 1] if "--pack" in args else None
    if out is None and "--publish" not in args:
        return
    # building the results mustn't wait on a site that doesn't answer
    if not refresh.nba_reachable():
        os.environ["COURTSIDE_NO_NBA"] = "1"
    built = snapshots()
    missing = {"findings", "projections"} - set(built)      # no games soon, or no headlines, is normal
    if missing:
        sys.exit(f"Couldn't build {', '.join(sorted(missing))}; nothing was published.")
    ready = answers(built)
    if len(ready) < 100:
        sys.exit(f"Only {len(ready)} answers could be prepared; nothing was published.")
    target = Path(out) if out else DB_PATH.with_name(ASSET)
    dbsync.pack(DB_PATH, target, built, ready)
    small = dbsync.pack_home(target.with_name(dbsync.HOME_ASSET), built, ready)
    print(f"{target}: {target.stat().st_size / 1e6:.0f} MB; {small.name}: {small.stat().st_size / 1e6:.1f} MB")
    bundle = desk_bundle(target.with_name(DESK_ASSET), built)
    if "--publish" in args:
        try:
            upload(target, small, *([bundle] if bundle else []))
        except FileNotFoundError:
            sys.exit(f"The gh tool isn't installed. Get it from https://cli.github.com, or upload {target} "
                     f"by hand to a release tagged '{TAG}'.")
        except subprocess.CalledProcessError as e:
            sys.exit(f"Upload failed: {e.stderr.strip()}")
        for f in (target, small, bundle):
            if f:
                f.unlink()
        print("Published.")


if __name__ == "__main__":
    main()
