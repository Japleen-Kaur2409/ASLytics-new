"""Export a fine-tuned gloss model to the quantised ONNX layout the extension loads.

    python export_onnx.py --model model/ --out onnx_browser/
    cp -R onnx_browser/. ../../extension/public/models/gloss/

Writes the tokenizer and config files at the top level and, under onnx/, the int8
encoder and the int8 merged decoder (one decoder file that works with and without
cached state, which is what transformers.js wants).
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

from optimum.exporters.onnx import main_export
from optimum.onnxruntime import ORTModelForSeq2SeqLM, ORTQuantizer
from optimum.onnxruntime.configuration import AutoQuantizationConfig
from transformers import AutoTokenizer

from glossdata import MAX_TARGET, PREFIX


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="model")
    parser.add_argument("--out", default="onnx_browser")
    parser.add_argument("--tokenizer", help="load the tokenizer from here instead (e.g. t5-small), for models whose "
                        "saved tokenizer files a different transformers version cannot read")
    parser.add_argument("--try", dest="samples", nargs="*", default=["Hello, my name is Sam.", "I don't like apples."])
    args = parser.parse_args()
    out = Path(args.out)
    (out / "onnx").mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        full = Path(tmp)
        main_export(args.model, output=full, task="text2text-generation-with-past")
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
        tokenizer.save_pretrained(out)
        for name in ("config.json", "generation_config.json"):
            if (full / name).exists():
                shutil.copy(full / name, out / name)
        config = AutoQuantizationConfig.arm64(is_static=False, per_channel=False)
        for name in ("encoder_model", "decoder_model_merged"):
            ORTQuantizer.from_pretrained(full, file_name=f"{name}.onnx").quantize(save_dir=out / "onnx", quantization_config=config)
    for leftover in (out / "onnx").glob("*.json"):
        leftover.unlink()

    total = sum(p.stat().st_size for p in (out / "onnx").glob("*.onnx")) / 1e6
    print(f"Quantised model: {total:.0f} MB in {out}/onnx")

    quantised = ORTModelForSeq2SeqLM.from_pretrained(
        out, subfolder="onnx",
        encoder_file_name="encoder_model_quantized.onnx",
        decoder_file_name="decoder_model_merged_quantized.onnx",
        use_merged=True,
    )
    for sentence in args.samples:
        ids = tokenizer(PREFIX + sentence, return_tensors="pt")
        gloss = tokenizer.decode(quantised.generate(**ids, max_length=MAX_TARGET)[0], skip_special_tokens=True)
        print(f"{sentence} -> {gloss}")


if __name__ == "__main__":
    main()
