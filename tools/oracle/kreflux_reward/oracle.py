#!/usr/bin/env python3
"""Official Transformers oracle for Kreflux-Reward-9B.

Pinned source contract:
  ModelScope Kreflux-AI/Kreflux-Reward-9B @ 9ab32077a19a73b78cf999e66647c3032561b21e
  model.safetensors SHA-256 70ccc0e1cb51b4622f4420f346e5787f1fc6388c72270724b1d18fe017ebb897
  torch==2.10.0, transformers==5.3.0

The script loads the original BF16 safetensors, renders the model's own
user/assistant template with enable_thinking=false, tokenizes with no added
special tokens, runs one single-sequence forward pass, and records the scalar
sequence-classification logit plus exact token IDs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer


def encode(tokenizer, prompt: str, response: str) -> tuple[str, list[int]]:
    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": response},
    ]
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    token_ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
    return rendered, token_ids


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--cases", type=Path, default=Path(__file__).with_name("cases.json"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--tokenize-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(max(1, args.threads))

    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    records = []
    for case in cases:
        rendered, token_ids = encode(tokenizer, case["prompt"], case["response"])
        records.append(
            {
                "id": case["id"],
                "prompt": case["prompt"],
                "response": case["response"],
                "rendered": rendered,
                "token_ids": token_ids,
                "score": None,
            }
        )

    if not args.tokenize_only:
        config = AutoConfig.from_pretrained(args.model, num_labels=1)
        config.get_text_config().num_labels = 1
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model,
            config=config,
            dtype=torch.bfloat16,
        ).to(args.device).eval()
        model.config.pad_token_id = tokenizer.pad_token_id
        with torch.inference_mode():
            for record in records:
                input_ids = torch.tensor(
                    [record["token_ids"]], dtype=torch.long, device=args.device
                )
                attention_mask = torch.ones_like(input_ids)
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                ).logits
                if logits.shape != (1, 1) or not torch.isfinite(logits).all():
                    raise RuntimeError(
                        f"{record['id']}: expected one finite reward, got {logits!r}"
                    )
                record["score"] = float(logits[0, 0].float().cpu().item())
                print(f"{record['id']}: {record['score']:+.9f}", flush=True)

    payload = {
        "model": "Kreflux-AI/Kreflux-Reward-9B",
        "revision": "9ab32077a19a73b78cf999e66647c3032561b21e",
        "model_sha256": "70ccc0e1cb51b4622f4420f346e5787f1fc6388c72270724b1d18fe017ebb897",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": args.device,
        "threads": args.threads,
        "dtype": "bfloat16",
        "cases": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
