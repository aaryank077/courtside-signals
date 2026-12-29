# Scheduling a story

Each story is a file in this folder. It shows up on the site at its publish time and
leaves at its end time, both US Eastern.

1. Start one:

   ```bash
   venv/bin/python stories.py --new "Spurs vs. Knicks: the rematch" "2026-12-25 09:00"
   ```

   or copy an older file.
2. Write it. Headings (`##`), paragraphs, bullets, numbered lists, tables, `**bold**` and
   `[links](https://...)` work.
3. Check it: `venv/bin/python stories.py` lists what's scheduled and points out mistakes.
4. Get it onto `main`. Render deploys it, and it stays hidden until its time.

| Setting | |
|---|---|
| `title`, `publish`, `ask` | needed. `ask` is the question on the button at the end, and the site has to be able to answer it |
| `until` | when it leaves. Without one, 7 days after `publish`; `never` keeps it |
| `date` | `2026-12-29`: shown under the title and on the card. Without one, no date shows |
| `kicker` | the small label above the title |
| `summary` | the sentence under the title |
| `big`, `small` | the number on the card, and what it means |
| `teams` | `SAS, NYK`: answers about these teams link to the story |

The home page shows four stories, scheduled ones first, newest on top. Explore has them all.

**Scheduling one the site writes itself:** a file with only `story`, `publish` and `until`
puts it first during that time and hides it otherwise. Its numbers still update daily.

```
---
story: expansion
publish: 2027-01-05
until: 2027-01-20
---
```

The repository is public, so a story can be read on GitHub before its time. Files starting
with `_` are ignored: a place for drafts.
