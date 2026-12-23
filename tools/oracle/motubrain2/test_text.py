"""Prepare the native T5Gemma Astribot fixture from saved official CPU outputs."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sampling", type=Path, required=True, help="Released Base sampling.json")
    parser.add_argument("--token-ids", type=Path, required=True, help="Official tokenizer IDs JSON")
    parser.add_argument("--reference", type=Path, required=True, help="Official F32 text and mask safetensors")
    parser.add_argument("--output", type=Path, required=True, help="Native text parity fixture directory")
    args = parser.parse_args()

    import torch
    from safetensors.torch import load_file, save_file

    sampling = json.loads(args.sampling.read_text(encoding="utf-8"))
    spec = sampling["io_contract"]["embodiments"]["astribot_s1"]
    example = spec["prompt_example"]
    prompt = spec["prompt_template"].format(instruction=example["instruction"])
    token_ids = json.loads(args.token_ids.read_text(encoding="utf-8"))
    if prompt != example["rendered"] or len(token_ids) != 154 or any(
        type(token) is not int or not 0 <= token < 256000 for token in token_ids
    ):
        parser.error("Expected the released Astribot prompt and all 154 T5Gemma token IDs")

    reference = load_file(args.reference)
    features = reference["text"]
    valid = reference["text_valid"]
    if (
        features.shape != (154, 3584)
        or features.dtype != torch.float32
        or not features.isfinite().all()
        or valid.shape != (154,)
        or valid.dtype != torch.bool
        or not valid.all()
    ):
        parser.error("Expected finite [154, 3584] F32 text features with all tokens valid")

    args.output.mkdir(parents=True, exist_ok=True)
    save_file({"text": features}, args.output / "features.safetensors")
    (args.output / "input.json").write_text(
        json.dumps({"prompt": prompt, "token_ids": token_ids}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
