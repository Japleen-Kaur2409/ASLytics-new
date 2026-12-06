# English → ASL gloss model

A small translator from an English sentence to ASL gloss: a sequence of sign names from the dictionary, plus `fs-WORD` for fingerspelled words. The extension runs it in the browser and plays one dictionary clip per sign.

## How the model is made

| Part | What it is |
|---|---|
| English sentences | How2Sign (`how2sign_realigned_train.csv`), instructional videos. CC BY-NC 4.0. |
| Gloss for each sentence | Written by Claude, in a Claude Code session or with `generate_pairs.py`, restricted to the 2,731 ASL Citizen sign names plus `fs-WORD`. **No ASL signer has reviewed it.** |
| Pairs | 7,200 (`pairs.jsonl`): 48,615 gloss tokens, 8% fingerspelled, 1,634 distinct signs used. |
| Model | `t5-small` (about 60 million parameters), input prefix `translate English to ASL gloss: `, at most 96 input and 64 output tokens. |
| Training (shipped model) | Kaggle T4 x2, 12 epochs, learning rate 1e-3, batch 32 per GPU, AdamW, linear schedule, no warmup, no label smoothing, greedy decoding. |
| Browser export | ONNX, dynamic int8, encoder plus merged decoder, about 78 MB, in `extension/public/models/gloss/`. |

Pairs, models and exports are not in git: they derive from How2Sign and ASL Citizen, which are research-only.

## Measuring

`glossdata.bucket` assigns every sentence to train (90%), dev (3%) or test (7%) from the sentence text alone, so the split never changes as pairs are added and extra data cannot leak into the test set. Of the 7,200 pairs, 525 are test and 221 dev. The dev set picks the best epoch; the test set is only used by `evaluate.py`.

```bash
python evaluate.py --model model_7200 --pairs pairs_clean.jsonl --signs ../../extension/public/lexicon/lexicon.json --repair
python evaluate.py --model ../../extension/public/models/gloss --onnx --pairs pairs_clean.jsonl --signs ... --repair   # the shipped int8 files
```

| Score | Meaning |
|---|---|
| `exact_match` | The whole gloss sentence is identical to the reference. Very strict. |
| `token_f1` | Overlap of signs, ignoring order. |
| `order` | Longest run of signs in the same order as the reference, over the longer sentence. Punishes English word order. |
| `chrf` | Character n-gram overlap; part credit for near misses. |
| `spelling_from_sentence` | Share of fingerspelled words that are real words of the English sentence. |
| `signs_playable` | Share of predicted signs the extension has a clip for (needs `--signs`). |

All of these measure agreement with machine-written gloss. They do not say the output is correct ASL; only pairs corrected by signers (`merge_feedback.py`) can.

## Results

The shipped model (`model_7200`) on the original 120 held-out sentences, which it was not trained on:

| What is measured | Exact match | Token F1 | Order |
|---|---|---|---|
| As recorded (PyTorch, greedy) | 13.3% | 0.702 | 0.633 |
| + variants mapped to one sign each | 13.3% | 0.705 | 0.636 |
| + fingerspelling repair | 13.3% | 0.709 | 0.637 |
| Beam search, 4 beams | 15.0% | 0.719 | 0.651 |
| int8 browser files, scored in Python in batches | 10.8% | 0.682 | 0.606 |

- The clean-up and repair steps barely move these numbers: only 63 words in the 120 sentences are fingerspelled, and 73% of them were already spelled right. The repair matters more on technical captions (`fs-INDEFENSE` → `fs-INFERENCE`), which this test set does not contain.
- Beam search helps, but the browser library decodes greedily, so the extension does not get that gain.
- Run one sentence per call through the browser library, the int8 model scored 0.696 and 13.3% against 0.702 and 13.3% unquantised. Batching is what hurts: shorter sentences keep generating after their end. The extension glosses one sentence per call.
- Earlier, with 2,400 pairs the same recipe scored token F1 0.61 and exact match 0.8%, so more pairs is the lever that has worked so far.
- `model_7200` saw most of the new 525-sentence test set during training, so it has no fair score there. The `old` run in `kaggle_train.ipynb` retrains it on the new split to give that baseline.

The open-model (Qwen2.5-7B) pair-writing trial kept 21 of 40 sentences after repair and retry, and what it kept was mostly English word order, so the full run was not done.

## Training a better model

| Step | Where | Command |
|---|---|---|
| 1. Clean the targets | Mac | `python normalise_pairs.py --pairs pairs.jsonl --signs ../../extension/public/lexicon/lexicon.json --out pairs_clean.jsonl` |
| 2. Train and compare | Kaggle, GPU T4 x2, Internet on | upload and run `kaggle_train.ipynb` with the private `kaggle_inputs` dataset attached |
| 3. Export the winner | Mac | unzip `models.zip`, then `python export_onnx.py --model model_<name> --out onnx_browser --tokenizer <base model>` |
| 4. Put it in the extension | Mac | `cp -R onnx_browser/. ../../extension/public/models/gloss/`, then `npm run package` in `extension/` |

`kaggle_train.ipynb` trains five models on identical data and prints one table: the old recipe, t5-small with warmup, label smoothing and best-epoch selection, the same with caption-style copies (`--captions`: a lower-case, unpunctuated copy of each sentence, as automatic captions are), `flan-t5-small`, and `flan-t5-base` (about 250 MB as int8).

`train.py --extra more.jsonl` adds training-only pairs: signer corrections from `merge_feedback.py`, or other pair files.

Setup: `uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt`. Tests: `../../pipeline/.venv/bin/python -m pytest .`

## Other scripts

- `generate_pairs.py`: has Claude write gloss for sentences in batches (needs API credentials).
- `prepare_kaggle_inputs.py`: builds the `kaggle_inputs/` folder to upload as a **private** Kaggle dataset.
- `kaggle_gloss.ipynb`, `kaggle_generate.py`, `trial_report.py`: the open-model pair-writing trial.
- `merge_feedback.py`: turns tester feedback from the extension into training pairs.

## Notes

- Models trained on Kaggle are saved by a newer `transformers` whose tokenizer files the pinned local version cannot read. Pass `--tokenizer t5-small` (or the base model used) to `export_onnx.py`; fine-tuning does not change the tokenizer.
- Training on an 8 GB Apple-silicon Mac is impractical (several seconds per step); use Kaggle.
- The gloss is fixed to sign names and fingerspelling. It cannot express classifiers, use of space or role shift.
