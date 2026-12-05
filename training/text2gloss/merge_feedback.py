"""Turn tester feedback exported from the extension into extra training pairs.

    python merge_feedback.py feedback/*.jsonl --out feedback_pairs.jsonl
    python train.py --pairs pairs.jsonl --extra feedback_pairs.jsonl --out model/

A thumbs-down with a correction becomes (english, correction). A thumbs-up on a
gloss-model caption becomes (english, gloss as signed). A thumbs-down without a
correction, or a thumbs-up on the word-by-word fallback, teaches the model nothing
and is only counted. Corrections using signs the dictionary does not have are
rejected and listed, so they can be fixed by hand.

Only feedback from testers who ticked "I sign ASL" is used, unless
--include-non-signers is given. Read the output before training on it.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

DEFAULT_LEXICON = Path(__file__).resolve().parents[2] / "extension/public/lexicon/lexicon.json"


def unknown_tokens(gloss: str, signs: set[str]) -> list[str]:
    """Tokens that are neither a dictionary sign nor fs-WORD fingerspelling."""
    return [t for t in gloss.split() if t not in signs and not (t.startswith("fs-") and len(t) > 3)]


def merge(entries: list[dict], signs: set[str], include_non_signers: bool = False) -> tuple[list[dict], Counter, list[dict]]:
    """Returns (pairs, counts by outcome, rejected entries). Later entries win; corrections beat thumbs-up."""
    chosen: dict[str, tuple[int, str]] = {}  # english -> (priority, gloss)
    counts: Counter = Counter()
    rejected: list[dict] = []
    for entry in entries:
        english = str(entry.get("english", "")).strip()
        rating = entry.get("rating")
        correction = str(entry.get("correction", "")).strip()
        if not english or rating not in ("up", "down"):
            counts["malformed"] += 1
            continue
        if entry.get("signer") is not True and not include_non_signers:
            counts["skipped: tester does not sign ASL"] += 1
            continue
        if rating == "down" and correction:
            priority, gloss, kind = 2, correction, "correction"
        elif rating == "up" and entry.get("source") == "model" and str(entry.get("gloss", "")).strip():
            priority, gloss, kind = 1, str(entry["gloss"]).strip(), "confirmed"
        else:
            counts["down without correction" if rating == "down" else "up on word-by-word"] += 1
            continue
        bad = unknown_tokens(gloss, signs)
        if bad:
            counts["rejected: unknown signs"] += 1
            rejected.append({"english": english, "gloss": gloss, "unknown": bad})
            continue
        counts[kind] += 1
        if english not in chosen or priority >= chosen[english][0]:
            chosen[english] = (priority, gloss)
    return [{"english": e, "gloss": g} for e, (_, g) in chosen.items()], counts, rejected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="+", type=Path, help="feedback .jsonl files exported by testers")
    parser.add_argument("--out", type=Path, default=Path("feedback_pairs.jsonl"))
    parser.add_argument("--lexicon", type=Path, default=DEFAULT_LEXICON, help="lexicon.json listing the signs the extension has")
    parser.add_argument("--include-non-signers", action="store_true", help="also use feedback from testers who did not tick 'I sign ASL'")
    args = parser.parse_args()

    signs = set(json.loads(args.lexicon.read_text())["signs"])
    entries = []
    for file in args.files:
        for line in file.read_text().splitlines():
            if line.strip():
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    entries.append({})
    pairs, counts, rejected = merge(entries, signs, args.include_non_signers)
    args.out.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs))

    print(f"{len(entries)} feedback entries from {len(args.files)} file(s) -> {len(pairs)} training pairs in {args.out}")
    for outcome, n in counts.most_common():
        print(f"  {n:5d}  {outcome}")
    for r in rejected:
        print(f"  rejected: {r['english']!r} -> {r['gloss']!r} (not in dictionary: {' '.join(r['unknown'])})")


if __name__ == "__main__":
    main()
