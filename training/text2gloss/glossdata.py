"""Shared data handling for the English -> ASL gloss model: loading pairs, the fixed
train/dev/test split, target clean-up and the fingerspelling repair that the extension
also applies (extension/src/gloss.ts). No heavy imports, so tests run without torch."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

PREFIX = "translate English to ASL gloss: "  # must match extension/src/glossModel.ts
MAX_SOURCE, MAX_TARGET = 96, 64
FS = "fs-"


def load_pairs(path: str | Path) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return [r for r in rows if r.get("ok", True) and r.get("gloss") and r.get("english")]


def load_signs(path: str | Path) -> list[str]:
    """Sign names from the extension's lexicon.json, or from a plain JSON list of names."""
    data = json.loads(Path(path).read_text())
    names = list(data["signs"]) if isinstance(data, dict) else list(data)
    return [n for n in names if not n.startswith(FS)]


# --- Split -------------------------------------------------------------------

def bucket(english: str) -> str:
    """Which set a sentence belongs to. Decided by the sentence alone, so it never
    changes as more pairs are added and a test sentence can never leak into training."""
    key = re.sub(r"[^a-z0-9]+", " ", english.lower()).strip()
    n = int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) % 100
    return "test" if n < 7 else "dev" if n < 10 else "train"


def split(pairs: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {"train": [], "dev": [], "test": []}
    for pair in pairs:
        out[bucket(pair["english"])].append(pair)
    return out


# --- Target clean-up ---------------------------------------------------------

class Canonical:
    """Maps a gloss token onto the sign the extension will actually play.

    ASL Citizen numbers variants (HOW1, HOW2). The pairs were written from sign names
    alone, so which number was chosen is arbitrary. Each name is mapped to one variant,
    by the same rule as GlossRepairer in the extension: shortest name, then alphabetical.
    A sign with no clip is fingerspelled instead.
    """

    def __init__(self, signs: list[str]) -> None:
        self.variants: dict[str, str] = {}
        for sign in sorted(signs, key=lambda s: (len(s), s)):
            self.variants.setdefault(re.sub(r"[^A-Z]", "", sign), sign)

    def token(self, token: str) -> str | None:
        if token.lower().startswith(FS):
            letters = re.sub(r"[^A-Z]", "", token[len(FS):].upper())
            return FS + letters if letters else None
        base = re.sub(r"[^A-Z]", "", token.upper())
        if not base:
            return None
        return self.variants.get(base) or (FS + base if 2 <= len(base) <= 12 else None)

    def gloss(self, gloss: str) -> str:
        return " ".join(t for t in (self.token(tok) for tok in gloss.split()) if t)


# --- Fingerspelling repair (mirrors repairSpelling in extension/src/gloss.ts) ---

def edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


MAX_SPELLING_ERROR = 0.4  # share of letters that may differ and still count as the same word
KEEP_UNMATCHED = 3        # a short spelling with no match is kept (OK, TV); a long one is noise


def source_words(english: str) -> list[str]:
    words = (re.sub(r"[^A-Z]", "", w) for w in re.split(r"[\s\-/]+", english.upper().replace("’", "'")))
    return [w for w in words if len(w) >= 2]


def repair_spelling(letters: str, words: list[str]) -> str | None:
    """The word from the sentence that a fingerspelled token most likely means.

    The model spells letter by letter from memory and garbles long or rare words
    (fs-INDEFENSE for "inference"). Fingerspelled words are almost always copied from
    the sentence, so the nearest source word is used instead. Returns None when nothing
    in the sentence is close and the token is too long to be a deliberate abbreviation.
    """
    if not letters or letters in words:
        return letters or None
    best, best_score = None, MAX_SPELLING_ERROR
    for word in words:
        if len(letters) >= 3 and word.startswith(letters):
            return word
        score = edit_distance(letters, word) / max(len(letters), len(word))
        if score < best_score or (score == best_score and best is None):
            best, best_score = word, score
    if best is not None and best_score <= MAX_SPELLING_ERROR:
        return best
    return letters if len(letters) <= KEEP_UNMATCHED else None


def repair_gloss(gloss: str, english: str) -> str:
    words, out = source_words(english), []
    for token in gloss.split():
        if token.lower().startswith(FS):
            fixed = repair_spelling(re.sub(r"[^A-Z]", "", token[len(FS):].upper()), words)
            if fixed:
                out.append(FS + fixed)
        else:
            out.append(token)
    return " ".join(out)


# --- Caption-style copies ------------------------------------------------------

def as_auto_caption(english: str) -> str:
    """The sentence as YouTube's automatic captions would show it: lower case, no punctuation."""
    text = re.sub(r"[^a-z0-9' ]+", " ", english.lower().replace("’", "'"))
    return re.sub(r"\s+", " ", text).strip()
