"""Clean gloss targets so they only name signs the extension can play.

    python normalise_pairs.py --pairs pairs.jsonl --signs ../../extension/public/lexicon/lexicon.json --out pairs_clean.jsonl

Numbered variants are mapped to one sign each and signs with no clip are fingerspelled
(see glossdata.Canonical). Pairs whose gloss ends up empty are dropped.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from glossdata import Canonical, load_pairs, load_signs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--signs", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    canonical = Canonical(load_signs(args.signs))
    kept = changed = 0
    with Path(args.out).open("w") as out:
        for pair in load_pairs(args.pairs):
            gloss = canonical.gloss(pair["gloss"])
            if not gloss:
                continue
            kept += 1
            changed += gloss != pair["gloss"]
            out.write(json.dumps({"english": pair["english"], "gloss": gloss}, ensure_ascii=False) + "\n")
    print(f"{kept} pairs written to {args.out}, {changed} changed")


if __name__ == "__main__":
    main()
