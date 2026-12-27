"""Run the pinned Transformers model on its source or on independently decoded GGUF weights."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import transformers
from transformers import (
    AutoConfig,
    AutoProcessor,
    GenerationConfig,
    Qwen3_5ForConditionalGeneration,
    initialization,
)

from .fixtures import DEFAULT_KINDS, PROMPTS, VIDEO_KINDS, fixtures, token_limit


def inputs(processor, kind, paths):
    content = []
    for path in paths:
        key = "video" if kind in VIDEO_KINDS else "image"
        content.append({"type": key, key: str(path)})
    content.append({"type": "text", "text": PROMPTS[kind]})
    return processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    )


class Weights:
    """Independent gguf-py decoder with the Qwen3.5 oracle's inverse head order."""

    def __init__(self, *paths):
        from tools.converter.thx02.convert_thx02 import checked_sha256
        from tools.converter.utils.gguf import _read_gguf
        from tools.converter.wall_brain.convert import REVISION

        self.tensors, self.raw = {}, {}
        for path in paths:
            meta, tensors = _read_gguf(path)
            if meta.get("wall_brain.source_revision") != REVISION:
                raise ValueError(f"wrong Wall-Brain revision in {path}")
            print(
                path.name,
                path.stat().st_size,
                checked_sha256(path),
                dict(Counter(t[0] for t in tensors.values())),
                flush=True,
            )
            data = np.memmap(path, mode="r", dtype=np.uint8)
            for key, (kind, dims, length, offset) in tensors.items():
                # restored_chunks uses the THX-02 name for the untied readout.
                name = "cls.output.weight" if key == "output.weight" else key
                if name in self.tensors:
                    raise ValueError(f"duplicate tensor {name}")
                self.tensors[name] = (kind, tuple(reversed(dims)))
                self.raw[name] = data[offset : offset + length].reshape(dims[-1], -1)

    def shape(self, name):
        return self.tensors[name][1]

    def rows(self, name, indices):
        from gguf import GGMLQuantizationType, dequantize

        values = dequantize(
            self.raw[name][indices], GGMLQuantizationType(self.tensors[name][0])
        )
        return values.reshape(len(indices), *self.shape(name)[1:])


def from_gguf(root, paths, activation_qdq, stream_weights):
    from tools.oracle.thx02.oracle import (
        ActivationQuantization,
        restored_chunks,
        source_mapping,
    )

    reader = Weights(*paths)
    config = AutoConfig.from_pretrained(root, local_files_only=True)
    config.dtype = config.text_config.dtype = config.vision_config.dtype = torch.float32
    with initialization.no_init_weights():
        model = Qwen3_5ForConditionalGeneration(config).eval()
    model.generation_config = GenerationConfig.from_pretrained(
        root, local_files_only=True
    )

    def restore(parameter, name):
        for start, end, block in restored_chunks(
            reader, name, parameter.shape, rows_per_chunk=1024
        ):
            parameter[start:end].copy_(torch.from_numpy(block))

    def stream(module, name):
        if isinstance(module, torch.nn.Embedding) and reader.shape(
            "token_embd.weight"
        ) != tuple(module.weight.shape):
            raise ValueError("wrong token embedding shape")

        # CPU empty_like can retain an entire model's worth of dirty allocator pages.
        placeholder = torch.nn.Parameter(
            torch.empty_like(module.weight, device="meta"), requires_grad=False
        )
        module.weight = placeholder

        def load(layer, args):
            layer.weight = torch.nn.Parameter(
                torch.empty_like(placeholder, device="cpu"), requires_grad=False
            )
            if isinstance(layer, torch.nn.Embedding):
                indices = args[0].unique()
                rows = reader.rows("token_embd.weight", indices.numpy())
                layer.weight.index_copy_(0, indices, torch.from_numpy(rows))
            else:
                restore(layer.weight, name)

        def release(layer, args, output):
            layer.weight = placeholder

        module.register_forward_pre_hook(load)
        module.register_forward_hook(release)

    loaded = set()
    for key, parameter in model.named_parameters():
        name = (
            "readout.weight" if key == "lm_head.weight" else key.removeprefix("model.")
        )
        module = model.get_submodule(key.rpartition(".")[0])
        if stream_weights and (
            module is model.get_input_embeddings()
            or (isinstance(module, torch.nn.Linear) and key.endswith(".weight"))
        ):
            stream(module, name)
        else:
            restore(parameter, name)
        loaded.update(source_mapping(name))
    if loaded != set(reader.tensors) or next(model.parameters()).dtype != torch.float32:
        raise ValueError("wrong model type or extra tensors")
    if activation_qdq:
        # Q4_1 shares Q4_0's activation blocks, never its weight decoder.
        activations = SimpleNamespace(
            tensors={
                key: (2 if kind == 3 else kind, shape)
                for key, (kind, shape) in reader.tensors.items()
            }
        )
        ActivationQuantization(model.model, activations, model.lm_head)
    return model


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--kinds", nargs="+", choices=PROMPTS, default=DEFAULT_KINDS)
    parser.add_argument("--inputs-only", action="store_true")
    parser.add_argument("--gguf", nargs=2, type=Path, metavar=("MODEL", "MMPROJ"))
    parser.add_argument("--activation-qdq", action="store_true")
    parser.add_argument(
        "--stream-weights",
        action="store_true",
        help="restore GGUF linear weights at each forward to bound RAM",
    )
    args = parser.parse_args()
    if (args.activation_qdq or args.stream_weights) and not args.gguf:
        parser.error("--activation-qdq and --stream-weights require --gguf")
    if args.gguf and args.dtype != "float32":
        parser.error("GGUF reference uses float32 computation")
    if transformers.__version__ != "5.6.2":
        raise ValueError("this oracle requires transformers==5.6.2")
    torch.set_num_threads(8)
    torch.manual_seed(0)
    files = fixtures(args.output / "fixtures")
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    batches = {k: inputs(processor, k, files[k]) for k in args.kinds}
    results = {}
    for kind, batch in batches.items():
        results[kind] = {
            k: v.tolist() for k, v in batch.items() if not k.startswith("pixel_values")
        }
        print(kind, {k: tuple(v.shape) for k, v in batch.items()}, flush=True)
        print(processor.tokenizer.decode(batch.input_ids[0])[-345:], flush=True)
    (args.output / "inputs.json").write_text(json.dumps(results))
    if args.inputs_only:
        return
    if args.gguf:
        model = from_gguf(
            args.model, args.gguf, args.activation_qdq, args.stream_weights
        )
    else:
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            args.model,
            dtype=getattr(torch, args.dtype),
            local_files_only=True,
        ).eval()
    for kind, batch in batches.items():
        positions, _ = model.model.get_rope_index(**batch)
        start = time.perf_counter()
        generated = model.generate(
            **batch,
            do_sample=False,
            use_cache=True,
            max_new_tokens=token_limit(kind),
            return_dict_in_generate=True,
            output_logits=True,
        )
        seconds = time.perf_counter() - start
        ids = generated.sequences[0, batch.input_ids.shape[1] :].tolist()
        logits = torch.stack(generated.logits)[:, 0].float().numpy()
        if not np.isfinite(logits).all():
            raise ValueError("non-finite logits")
        np.save(args.output / f"{kind}.npy", logits)
        results[kind].update(
            positions=positions[:, 0].T.tolist(),
            tokens=ids,
            text=processor.decode(ids, skip_special_tokens=True),
            seconds=seconds,
        )
        print(kind, seconds, ids, repr(results[kind]["text"]), flush=True)
        (args.output / "reference.json").write_text(
            json.dumps(results, ensure_ascii=False)
        )


if __name__ == "__main__":
    main()
