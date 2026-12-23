"""Run the pinned ModelScope implementation on CPU, optionally replacing
Thinker matrices with independently decoded GGUF blocks (gguf-py)."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoProcessor

PROMPTS = {
    "text": "What is the capital of France?",
    "audio": "Is there a sound?",
    "image": "What color is the image?",
    "video": "What color is the video?",
}


def cases(root, processor, prompts):
    from PIL import Image
    for kind, prompt in prompts.items():
        if kind == "image":
            with Image.open(root / "red.png") as image:
                batch = processor(text=prompt, return_tensors="pt", images=image)
        else:
            options = {
                "text": {},
                "audio": {"audio": str(root / "tone.wav")},
                "video": {"videos": str(root / "red.mp4")},
            }
            batch = processor(text=prompt, return_tensors="pt", **options[kind])
        yield kind, batch


def install(model, path):
    from gguf import GGMLQuantizationType, dequantize
    from tools.converter.utils.gguf import _read_gguf
    from tools.converter.thx02.convert_thx02 import tensor_specs
    _, tensors = _read_gguf(path)
    cfg = model.config.thinker_config.to_dict()
    for spec in tensor_specs(cfg, include_readout=False):
        if spec.vision or spec.kind != "matrix":
            continue
        param = model.thinker.model.get_parameter(spec.source)
        kind, dims, length, offset = tensors[spec.name]
        assert tuple(param.shape) == tuple(reversed(dims))
        raw = np.memmap(path, mode="r", offset=offset, dtype=np.uint8,
                        shape=(param.shape[0], length // param.shape[0]))
        # Keep the large tied embedding out of the temporary allocation.
        for start in range(0, param.shape[0], 1024):
            block = dequantize(raw[start:start + 1024], GGMLQuantizationType(kind))
            param[start:start + 1024].copy_(torch.from_numpy(block.copy()))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gguf", type=Path, nargs="*")
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--tokens", type=int, default=3)
    parser.add_argument("--kinds", nargs="+", choices=list(PROMPTS), default=list(PROMPTS))
    parser.add_argument("--audio-prompt", default=PROMPTS["audio"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    opts = dict(trust_remote_code=True, local_files_only=True)
    p = AutoProcessor.from_pretrained(args.model, **opts)
    prompts = {k: args.audio_prompt if k == "audio" else PROMPTS[k] for k in args.kinds}
    inputs = dict(cases(args.fixtures, p, prompts))
    args.output.mkdir(exist_ok=True, parents=True)
    for k, x in inputs.items():
        print(k, x.input_ids.tolist(), flush=True)
    m = AutoModel.from_pretrained(args.model, dtype="auto" if args.auto else torch.float32, **opts).eval()
    for path in args.gguf or [None]:
        if path:
            install(m, path)
        report = {}
        for k, x in inputs.items():
            start = time.monotonic()
            seq = m.generate(**x, max_new_tokens=args.tokens, do_sample=False, output_scores=True, return_dict_in_generate=True)
            elapsed = time.monotonic() - start
            ids = seq.sequences[0, x.input_ids.numel():].tolist()
            report[k] = dict(prompt=prompts[k], input=x.input_ids[0].tolist(), ids=ids, text=p.decode(ids),
                             seconds=elapsed, top3=[dict(ids=v.topk(3).indices[0].tolist(),
                             logits=v.topk(3).values[0].tolist()) for v in seq.scores])
            print(k, ids, report[k]["text"], elapsed, flush=True)
            suffix = path.stem if path else "source"
            (args.output / (suffix + ".json")).write_text(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
