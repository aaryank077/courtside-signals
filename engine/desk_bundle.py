"""What the private desk (courtside-desk) needs to know, in one small file.

The nightly job adds it to the `data` release, so the desk never downloads the
database and holds none of the models. The release is public: nothing here is
about visitors, and nothing the editor saved is in it.

    format, built_at, data_through
    ranking      the latest Monday: each team's place, tier, strength, record, place the
                 week before, what moved it, and the week's results
    ahead        the same as of last night, or null
    games        the next 14 days, with places, what's at stake and how much each matters
    suggestions  {monday: [{q, why, from}]} for this week and next; the rules answer each one
"""

import gzip
import json
from datetime import datetime
from pathlib import Path

from engine import desk as D, desk_room as R, refresh

FORMAT = 1
DAYS = 14


def build(conn, built=None, now=None):
    """built: the night's other results (update.py `snapshots`), for headlines and models."""
    from engine import next_questions
    built = built or {}
    ranking = R.rankings(conn)
    if not ranking:
        ahead = None
    else:
        # the editor's own work never goes in a public file
        ranking = {k: ranking[k] for k in ("monday", "before", "tiers", "teams", "explained", "ahead")}
        ahead = ranking.pop("ahead")
    try:
        context = next_questions.context(conn, built.get("projections") or next_questions.stored(conn))
    except Exception as e:                  # the bundle is still worth having without them
        print(f"  [desk] no team suggestions: {e}", flush=True)
        context = None
    through = refresh.data_through(conn)
    return {"format": FORMAT, "built_at": (now or datetime.now(D.S.EASTERN)).isoformat(timespec="minutes"), "data_through": str(through)[:10] if through else None,
            "ranking": ranking, "ahead": ahead, "games": R.matchups(conn, days=DAYS),
            "suggestions": {week: R.suggestions(conn, week, context, built.get("signals"), doc={}) for week in (D.monday(), D.monday(ahead=1))}}


def write(out, bundle):
    out = Path(out)
    out.write_bytes(gzip.compress(json.dumps(bundle, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o), separators=(",", ":")).encode(), 9))
    return out
