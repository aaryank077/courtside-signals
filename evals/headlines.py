"""Score headline framing (story kind and main player) for rules and a model.

    venv/bin/python -m evals.headlines                 # rules only, free
    venv/bin/python -m evals.headlines --model claude-opus-5-5
    venv/bin/python -m evals.headlines --model ollama/qwen2.5-coder:3b

evals/headlines.jsonl holds 50 ESPN headlines from 2026-12-15 with a gold
kind and main player. The labels started from the rules' output and were
corrected by hand, so they may lean toward what the rules already get right.
Also reports how many headlines yield at least one answerable question.
"""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

os.environ["COURTSIDE_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import headlines as H  # noqa: E402

CASES = ROOT / "evals" / "headlines.jsonl"


def load(path=CASES):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def score(cases, framer):
    kind_ok = player_ok = yielded = 0
    misses = []
    for case in cases:
        frame = framer(case) or H.empty_frame()
        k = frame["kind"] == case["kind"]
        p = frame["main_player"] == case["main_player"]
        kind_ok += k
        player_ok += p
        yielded += bool(H.questions(frame))
        if not (k and p):
            misses.append((case["id"], case["kind"], frame["kind"], case["main_player"],
                           frame["main_player"], case["title"][:70]))
    n = len(cases)
    return {"n": n, "kind": kind_ok / n, "player": player_ok / n, "yield": yielded / n,
            "misses": misses}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", help="also score a model framer (Claude or ollama/<name>)")
    args = ap.parse_args()
    cases = load()
    runs = {"rules": score(cases, lambda c: H.frame_with_rules(c["title"], c["body"]))}
    if args.model:
        runs[args.model] = score(cases, lambda c: H.frame_with_model(c["title"], c["body"],
                                                                     model=args.model))
    print("| Framer | Kind | Main player | Headlines with a question |")
    print("|---|---:|---:|---:|")
    for name, r in runs.items():
        print(f"| `{name}` | {r['kind']:.0%} | {r['player']:.0%} | {r['yield']:.0%} |")
    for name, r in runs.items():
        print(f"\n{name} misses (gold kind / got, gold player / got):", file=sys.stderr)
        for m in r["misses"]:
            print(f"  {m[0]} {m[1]}/{m[2]}  {m[3]!r}/{m[4]!r}  {m[5]}", file=sys.stderr)
    print("\nGold kinds:", dict(Counter(c["kind"] for c in cases)), file=sys.stderr)


if __name__ == "__main__":
    main()
