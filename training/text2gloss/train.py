"""Fine-tune a T5-family model to translate English into ASL gloss.

    python train.py --pairs pairs.jsonl --out model/

Pairs are split by sentence into train / dev / test (glossdata.bucket). The dev set picks
the best epoch; the test set is never seen here and is scored afterwards by evaluate.py.
Runs on a Kaggle GPU or an Apple-silicon Mac; on CPU only for smoke tests.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

from glossdata import MAX_SOURCE, MAX_TARGET, PREFIX, as_auto_caption, bucket, load_pairs, split
from metrics import order_score, token_f1


class Pairs(Dataset):
    def __init__(self, pairs: list[dict], tokenizer) -> None:
        self.pairs, self.tokenizer = pairs, tokenizer

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int) -> dict:
        pair = self.pairs[i]
        item = self.tokenizer(PREFIX + pair["english"], max_length=MAX_SOURCE, truncation=True)
        item["labels"] = self.tokenizer(text_target=pair["gloss"], max_length=MAX_TARGET, truncation=True)["input_ids"]
        return item


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--extra", nargs="*", default=[], help="more pair files, used for training only")
    parser.add_argument("--out", default="model")
    parser.add_argument("--base", default="t5-small")
    parser.add_argument("--epochs", type=float, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup", type=float, default=0.05, help="share of steps spent warming the learning rate up")
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--beams", type=int, default=1,
                        help="beam width when scoring. Keep 1: the browser library decodes greedily, so that is what ships")
    parser.add_argument("--fp16", action="store_true", help="half precision on GPU; faster, but flan-t5 models can diverge with it")
    parser.add_argument("--captions", action="store_true",
                        help="also train on a lower-case, unpunctuated copy of each sentence, as automatic captions are")
    args = parser.parse_args()

    sets = split(load_pairs(args.pairs))
    train, dev = sets["train"], sets["dev"]
    for path in args.extra:
        # Extra data never reaches dev or test, whichever file a sentence arrives in.
        train += [p for p in load_pairs(path) if bucket(p["english"]) == "train"]
    if args.captions:
        copies = [{"english": as_auto_caption(p["english"]), "gloss": p["gloss"]} for p in train]
        train += [c for c, p in zip(copies, list(train)) if c["english"] and c["english"] != p["english"]]
    print(f"{len(train)} training pairs, {len(dev)} dev, {len(sets['test'])} test (not used here)")

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.base)
    model.generation_config.num_beams = args.beams
    model.generation_config.max_length = MAX_TARGET

    def metrics(prediction) -> dict:
        labels = np.where(prediction.label_ids < 0, tokenizer.pad_token_id, prediction.label_ids)
        predictions = np.where(prediction.predictions < 0, tokenizer.pad_token_id, prediction.predictions)
        decoded = [d.strip() for d in tokenizer.batch_decode(predictions, skip_special_tokens=True)]
        references = [r.strip() for r in tokenizer.batch_decode(labels, skip_special_tokens=True)]
        return {
            "exact_match": float(np.mean([d == r for d, r in zip(decoded, references)])),
            "token_f1": float(np.mean([token_f1(d, r) for d, r in zip(decoded, references)])),
            "order": float(np.mean([order_score(d, r) for d, r in zip(decoded, references)])),
        }

    trainer = Seq2SeqTrainer(
        model=model,
        args=Seq2SeqTrainingArguments(
            output_dir=f"{args.out}/checkpoints",
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size * 2,
            learning_rate=args.lr,
            warmup_ratio=args.warmup,
            label_smoothing_factor=args.label_smoothing,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            load_best_model_at_end=True,
            metric_for_best_model="token_f1",
            greater_is_better=True,
            predict_with_generate=True,
            generation_max_length=MAX_TARGET,
            generation_num_beams=args.beams,
            fp16=args.fp16 and torch.cuda.is_available(),
            logging_steps=50,
            report_to=[],
        ),
        train_dataset=Pairs(train, tokenizer),
        eval_dataset=Pairs(dev, tokenizer),
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        compute_metrics=metrics,
    )
    trainer.train()
    result = trainer.evaluate()
    print(result)
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    Path(args.out, "training_run.json").write_text(json.dumps({"args": vars(args), "train_pairs": len(train), "dev": result}, indent=2) + "\n")


if __name__ == "__main__":
    main()
