"""Scores for predicted gloss against reference gloss. Pure Python."""

from __future__ import annotations

import re
from collections import Counter

from glossdata import FS, source_words


def token_f1(predicted: str, reference: str) -> float:
    p, r = predicted.split(), reference.split()
    if not p or not r:
        return float(p == r)
    overlap = sum((Counter(p) & Counter(r)).values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(p), overlap / len(r)
    return 2 * precision * recall / (precision + recall)


def order_score(predicted: str, reference: str) -> float:
    """Longest common subsequence of signs over the longer sentence: 1.0 only when the
    same signs come in the same order. Unlike token F1 this punishes English word order."""
    p, r = predicted.split(), reference.split()
    if not p or not r:
        return float(p == r)
    row = [0] * (len(r) + 1)
    for a in p:
        previous = 0
        for j, b in enumerate(r, 1):
            previous, row[j] = row[j], previous + 1 if a == b else max(row[j], row[j - 1])
    return row[-1] / max(len(p), len(r))


def chrf(predicted: str, reference: str, n: int = 6, beta: float = 2.0) -> float:
    """Character n-gram F-score (chrF): gives part credit for near misses such as a
    misspelled fingerspelled word or APPLE1 for APPLE."""
    def grams(text: str, k: int) -> Counter:
        text = re.sub(r"\s+", " ", text.strip())
        return Counter(text[i:i + k] for i in range(len(text) - k + 1))
    scores = []
    for k in range(1, n + 1):
        p, r = grams(predicted, k), grams(reference, k)
        if not p or not r:
            continue
        overlap = sum((p & r).values())
        precision, recall = overlap / sum(p.values()), overlap / sum(r.values())
        scores.append((precision, recall))
    if not scores:
        return float(predicted.strip() == reference.strip())
    precision = sum(s[0] for s in scores) / len(scores)
    recall = sum(s[1] for s in scores) / len(scores)
    if precision + recall == 0:
        return 0.0
    return (1 + beta**2) * precision * recall / (beta**2 * precision + recall)


def score(predictions: list[str], references: list[str], english: list[str], signs: set[str] | None = None) -> dict:
    """Averages over a test set. `signs` (names the extension has clips for) adds the
    share of predicted signs that can actually be played."""
    n = len(predictions)
    spelled = spelled_ok = played = playable = 0
    for prediction, sentence in zip(predictions, english):
        words = set(source_words(sentence))
        for token in prediction.split():
            if token.startswith(FS):
                spelled += 1
                spelled_ok += token[len(FS):] in words
            elif signs is not None:
                played += 1
                playable += token in signs
    out = {
        "sentences": n,
        "exact_match": sum(p.strip() == r.strip() for p, r in zip(predictions, references)) / n,
        "token_f1": sum(token_f1(p, r) for p, r in zip(predictions, references)) / n,
        "order": sum(order_score(p, r) for p, r in zip(predictions, references)) / n,
        "chrf": sum(chrf(p, r) for p, r in zip(predictions, references)) / n,
        "spelled_words": spelled,
        "spelling_from_sentence": spelled_ok / spelled if spelled else 1.0,
    }
    if signs is not None:
        out["signs_playable"] = playable / played if played else 1.0
    return out
