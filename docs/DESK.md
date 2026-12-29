# The desk

`/desk` is where the site is run from, on a computer or a phone. Drafts are only seen there; Publish puts
them on the site within a minute, with no deploy.

| Section | What it's for |
|---|---|
| **Rankings** | What moved each team this week, cause by cause, and where it stands after last night's games. Write an intro or add a note under a team. The order is the model's and can't be changed |
| **Games** | The next seven days, with what each game could do to the ranking |
| **Questions** | Pick up to six for the home page, for this week or next. Suggestions come from the rankings, the games, your posts, headlines and what visitors ask. The answer shows before you publish |
| **Notes** | Short notes for the home page or the rankings, now or at a set time. Name a team and the note is on its page too |
| **Posts** | Paste Reddit or X links, or a post's text. Each becomes questions the site can answer |

Rankings changes and questions belong to their week: on Monday the new ranking starts from the model again.

**The order is fixed.** It comes from the model. Nobody can move a team, here or anywhere else.

**The bars.** A team's strength is split into what it comes from (`causes` in `engine/power_words.py`). The parts add up
to the whole, so the change in each since last week adds up to the move. The nightly job works them out.

## Turning it on

1. Make a **private** repository for the desk's work, such as `courtside-desk-data`, with a README so it isn't empty.
   Everything is one file there, `desk.json`, and each save is a commit, so any version can be read back.
2. Make a [fine-grained token](https://github.com/settings/personal-access-tokens/new) for that repository only, with
   **Contents: Read and write**. Note when it expires: saving stops then.
3. Set three variables on the host: `COURTSIDE_DESK_PASSWORD` (long and used nowhere else), `COURTSIDE_DESK_REPO` (`you/courtside-desk-data`)
   and `COURTSIDE_DESK_TOKEN`. On Cloud Run, keep the password and the token in Secret Manager.
4. Run the nightly job once by hand (Actions > Update data > Run workflow), so the bars have their numbers.

On your own computer only the password is needed; the work is saved in `desk.json` next to the database:

```bash
COURTSIDE_DESK_PASSWORD=something venv/bin/python server.py
```

## The private desk

[courtside-desk](https://github.com/aaryank077/courtside-desk) is a desk of its own that also does stories, headlines and the
site's words and look. It writes `published.json` in the same data repository, and this site reads it (`engine/editorial.py`)
once these are set. Until then, everything above works as before.

| Variable | |
|---|---|
| `COURTSIDE_EDITORIAL_REPO` | the data repository, like `you/courtside-desk-data` |
| `COURTSIDE_EDITORIAL_TOKEN` | a second fine-grained token for it, with **Contents: Read-only** |
| `DESK_API_KEY` | the same long random text here and at the desk. It opens `/api/internal/check` and `/api/internal/questions`; without it they're a 404 |

As soon as there is a `published.json`, it's what readers get, and what's saved in the built-in desk no longer shows until the
new one publishes it. The nightly job adds `desk-bundle.json.gz` to the `data` release for it (`engine/desk_bundle.py`). `engine/look.py`
is the same file as `desk/look.py` there.

## Good to know

- Reddit and X can refuse a server's request. The desk says so; paste the text with the link on its own line instead.
- Changing the password signs everyone out. Signing in is limited to eight tries in ten minutes per address.
- With more than one server running, the others pick up a change within about a minute of someone visiting them.

The code: `engine/desk.py` (what can be published), `engine/desk_room.py` (what the desk shows), `engine/desk_store.py`
(saving and signing in), `web/desk.html` (the page).
