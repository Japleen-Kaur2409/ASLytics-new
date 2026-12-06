"""Score a trained gloss model on held-out pairs.

    python evaluate.py --model model_7200 --pairs pairs.jsonl --signs ../../extension/public/lexicon/lexicon.json

By default it scores the fixed test split of --pairs (see glossdata.bucket). Use
--all to score every line of a file that is already a test set, such as captions_test.jsonl.
--onnx scores a quantised browser export instead of the PyTorch model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from glossdata import MAX_SOURCE, MAX_TARGET, PREFIX, Canonical, load_pairs, load_signs, repair_gloss, split
from metrics import score


def generate(model_dir: str, sentences: list[str], onnx: bool, beams: int, batch_size: int = 32) -> list[str]:
    import torch
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if onnx:
        from optimum.onnxruntime import ORTModelForSeq2SeqLM
        # The layout export_onnx.py writes, which is also what the extension ships.
        model, device = ORTModelForSeq2SeqLM.from_pretrained(
            model_dir, subfolder="onnx", use_merged=True,
            encoder_file_name="encoder_model_quantized.onnx", decoder_file_name="decoder_model_merged_quantized.onnx",
        ), "cpu"
    else:
        from transformers import AutoModelForSeq2SeqLM
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(device).eval()
    out: list[str] = []
    for i in range(0, len(sentences), batch_size):
        batch = tokenizer([PREFIX + s for s in sentences[i:i + batch_size]], return_tensors="pt", padding=True,
                          truncation=True, max_length=MAX_SOURCE).to(device)
        with torch.no_grad():
            ids = model.generate(**batch, max_length=MAX_TARGET, num_beams=beams)
        out += [text.strip() for text in tokenizer.batch_decode(ids, skip_special_tokens=True)]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--all", action="store_true", help="score every pair in the file, not just its test split")
    parser.add_argument("--subset", choices=["test", "dev"], default="test")
    parser.add_argument("--signs", help="lexicon.json or a JSON list of sign names")
    parser.add_argument("--canonical", action="store_true", help="map numbered variants to one sign on both sides before scoring")
    parser.add_argument("--repair", action="store_true", help="apply the fingerspelling repair the extension applies")
    parser.add_argument("--onnx", action="store_true")
    parser.add_argument("--beams", type=int, default=1)
    parser.add_argument("--show", type=int, default=0, help="print this many examples")
    parser.add_argument("--json", help="write the scores to this file")
    args = parser.parse_args()

    pairs = load_pairs(args.pairs)
    if not args.all:
        pairs = split(pairs)[args.subset]
    english = [p["english"] for p in pairs]
    references = [p["gloss"] for p in pairs]
    predictions = generate(args.model, english, args.onnx, args.beams)

    signs = load_signs(args.signs) if args.signs else None
    if args.canonical:
        if signs is None:
            parser.error("--canonical needs --signs")
        canonical = Canonical(signs)
        predictions = [canonical.gloss(p) for p in predictions]
        references = [canonical.gloss(r) for r in references]
    if args.repair:
        predictions = [repair_gloss(p, e) for p, e in zip(predictions, english)]

    result = score(predictions, references, english, set(signs) if signs else None)
    for key, value in result.items():
        print(f"{key:24} {value:.3f}" if isinstance(value, float) else f"{key:24} {value}")
    for e, r, p in list(zip(english, references, predictions))[: args.show]:
        print(f"\n{e}\n  expected: {r}\n  got:      {p}")
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
