#!/usr/bin/env python3
"""Dump the official VibeVoice decoder's per-layer hidden state for one row.

The upstream model is loaded from the pinned checkout and fed the same input
rows as the numpy oracle, so its per-layer hidden states can be compared with
`tools/oracle/vibevoice/vibevoice_llm_oracle.py`'s dumps. The last row is the
one the oracle dumps.

Usage:
  PYTHONPATH=<upstream checkout> tools/oracle/vibevoice/.venv/bin/python \
      tools/oracle/vibevoice/vibevoice_upstream_hidden.py \
      --upstream-dir <checkout> --model-dir models/VibeVoice-ASR-Streaming-1.5B \
      --embedding-dump /tmp/vv-oracle-15b/vibevoice_oracle_combined.f32 \
      --prompt-ids 2610,525,... --speech-start-id 151646 --speech-end-id 151647 \
      --out-dir /tmp/vv-oracle-15b/llm-upstream
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream-dir", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--embedding-dump", required=True)
    parser.add_argument("--prompt-ids", required=True)
    parser.add_argument("--speech-start-id", type=int, required=True)
    parser.add_argument("--speech-end-id", type=int, required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--dtype", default="bfloat16")
    args = parser.parse_args()

    upstream = Path(args.upstream_dir).resolve()
    if str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))

    import torch
    from vibevoice.modular.modeling_vibevoice_asr import VibeVoiceASRForConditionalGeneration

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    model = VibeVoiceASRForConditionalGeneration.from_pretrained(
        str(Path(args.model_dir).resolve()),
        torch_dtype=dtype,
        attn_implementation="eager",
    ).eval()

    ids = [int(value) for value in args.prompt_ids.split(",")]
    embeddings = np.fromfile(args.embedding_dump, dtype="<f4")
    hidden = model.get_input_embeddings().weight.shape[1]
    audio = embeddings.reshape(-1, hidden)

    rows = np.vstack(
        [
            model.get_input_embeddings()(
                torch.tensor([ids + [args.speech_start_id]])
            )
            .detach()
            .float()
            .numpy()[0],
            audio,
            model.get_input_embeddings()(
                torch.tensor([[args.speech_end_id]])
            )
            .detach()
            .float()
            .numpy()[0],
        ]
    )
    inputs_embeds = torch.from_numpy(rows.astype(np.float32)).unsqueeze(0).to(dtype)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        outputs = model.model(
            inputs_embeds=inputs_embeds,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
    # hidden_states[0] is the embedding output, [i] the output of layer i-1
    for layer, state in enumerate(outputs.hidden_states):
        np.asarray(state[0, -1, :].detach().float().numpy(), dtype=np.float32).tofile(
            out_dir / f"vibevoice_llm_layer_{layer - 1:02d}.f32"
        )
    (out_dir / "vibevoice_llm_manifest.json").write_text(
        json.dumps({"layers": len(outputs.hidden_states) - 1, "hidden_size": hidden}) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(outputs.hidden_states) - 1} layer dumps to {out_dir}")


if __name__ == "__main__":
    main()
