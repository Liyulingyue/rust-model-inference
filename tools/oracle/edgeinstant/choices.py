"""Project the pinned Thinker's last logits onto the repository's JEV labels."""
import argparse
import json
from functools import partial
from pathlib import Path

import torch
from transformers import AutoModel, AutoProcessor

from tools.oracle.edgeinstant.reference import cases, install
from tools.oracle.edgeinstant.validate import CONTEXT, FILES, QUESTION

SYSTEM = ("Answer the question using the supplied context and candidate answers. "
          "Select the single best answer. Reply with only its letter label.")
# Match jev_payload_json's order and spacing, including the comma between choices.
PAYLOAD = (f'{{"context": {json.dumps(CONTEXT)}, "question": {json.dumps(QUESTION)}, '
           '"candidates": {"A": "Yes","B": "No"}}')


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("input_trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gguf", type=Path, nargs="*")
    args = parser.parse_args()
    torch.set_num_threads(4)
    opts = dict(trust_remote_code=True, local_files_only=True)
    processor = AutoProcessor.from_pretrained(args.model, **opts)
    labels = [processor.tokenizer.encode(k, add_special_tokens=False) for k in ("A", "B")]
    if any(len(ids) != 1 for ids in labels):
        raise ValueError("Expected one token per label")
    inputs = dict(cases(args.fixtures, partial(processor, system_prompt=SYSTEM),
                        dict.fromkeys(FILES, PAYLOAD)))
    rows = [json.loads(line)["token_ids"] for line in args.input_trace.read_text().splitlines()]
    for (kind, batch), ids in zip(inputs.items(), rows, strict=True):
        if ids != batch.input_ids[0].tolist():
            raise ValueError(f"Different JEV prompt for {kind}")
        print(kind, len(ids), flush=True)
    model = AutoModel.from_pretrained(args.model, dtype="auto", **opts).eval()
    results = {}
    for path in [None, *(args.gguf or [])]:
        if path:
            install(model, path)
        name = path.stem if path else "source"
        results[name] = {}
        for kind, batch in inputs.items():
            logits = model(**batch, logits_to_keep=1).logits[0, -1, [ids[0] for ids in labels]]
            pair = logits.float().softmax(dim=-1).tolist()
            results[name][kind] = pair
            print(name, kind, pair, flush=True)
        args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
