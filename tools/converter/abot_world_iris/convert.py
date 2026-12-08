"""Export the released Iris DiT and its inference components as GGUF."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from itertools import islice, repeat
from multiprocessing import get_context
from pathlib import Path

import torch
from safetensors import safe_open

from tools.converter.abot_world_iris.contract import (
    DIGESTS,
    component_tensors,
    sha256,
    verified,
    write_atomically,
)
from tools.converter.utils.gguf import GgufWriter, _tensor_nbytes, gguf_dims
from tools.converter.utils.quantize_gguf import BLOCK_FORMATS, FILE_TYPES, quantize_tensor

ARCH = "abot_world_iris"
REVISION = "b6476ea74e556817bfa2a2b2496a9aa6dbe4814b"
TYPES = {torch.float32: (0, torch.int32), torch.float16: (1, torch.int16),
         torch.bfloat16: (30, torch.int16)}


def map_dit(name, tensor):
    if name in ("patch_embedding.weight", "act_control_adapter.conv.weight"):
        tensor = tensor.flatten(1)
    return "iris." + name, tensor


def add_tensor(writer, name, tensor, fmt=None, pool=None):
    dims = gguf_dims(tuple(tensor.shape))
    source_type, integer = TYPES[tensor.dtype]
    target = source_type
    if fmt == "f32":
        target = 0
    elif fmt is not None:
        block, kind = BLOCK_FORMATS[fmt]
        if len(dims) == 2 and dims[0] % block == 0:
            target = kind
    # Slice on row boundaries, including for K-quants, so no block crosses a row.
    rows = max(1, (4 * 1024 * 1024) // (tensor.numel() // tensor.shape[0] * 4))

    def source_chunks():
        for start in range(0, tensor.shape[0], rows):
            values = tensor[start:start + rows].contiguous()
            if target == 0:
                yield values.float().numpy().astype("<f4", copy=False).tobytes(), len(values)
            else:
                dtype = "<i2" if integer == torch.int16 else "<i4"
                yield values.view(integer).numpy().astype(dtype, copy=False).tobytes(), len(values)

    def chunks():
        source = source_chunks()
        if target == source_type or target == 0:
            yield from (raw for raw, _ in source)
            return
        if pool is None:
            outputs = (quantize_tensor(name, raw, source_type, (dims[0], count), fmt)
                       for raw, count in source)
            yield from checked_chunks(name, target, outputs)
        else:
            # Keep work and returned buffers bounded while workers encode disjoint rows.
            while batch := list(islice(source, 8)):
                raw, counts = zip(*batch)
                outputs = pool.map(quantize_tensor, repeat(name), raw, repeat(source_type),
                                   ((dims[0], count) for count in counts), repeat(fmt))
                yield from checked_chunks(name, target, outputs)

    writer.add_tensor_chunks(name, target, dims, _tensor_nbytes(target, dims), chunks)


def checked_chunks(name, expected, outputs):
    for kind, raw in outputs:
        if kind != expected:
            raise ValueError(f"{name}: unexpected converted tensor type {kind}")
        yield raw


def convert(root, output, component, fmt, decoder="tae"):
    def write(temp):
        writer = GgufWriter(temp)
        writer.add_meta("general.architecture", ARCH if component == "dit" else ARCH + "_components")
        writer.add_meta("general.name", "ABot-World 0.5 Iris")
        writer.add_meta(ARCH + ".revision", REVISION)
        if component == "dit":
            config = verified(root, "config.json").read_text()
            writer.add_meta(ARCH + ".config", config)
            writer.add_meta("general.file_type", FILE_TYPES[fmt])
            checkpoint = verified(root, "diffusion_pytorch_model.safetensors")
            with ExitStack() as stack:
                state = stack.enter_context(safe_open(checkpoint, framework="pt", device="cpu"))
                pool = None
                if fmt.endswith("_k"):
                    pool = stack.enter_context(ProcessPoolExecutor(max_workers=4, mp_context=get_context("forkserver")))
                if len(state.keys()) != 831:
                    raise ValueError("expected 831 Iris DiT tensors")
                for name in state.keys():
                    target, tensor = map_dit(name, state.get_tensor(name))
                    # The action adapter is shared across the DiT storage formats.
                    storage = fmt if tensor.ndim == 2 and not name.startswith("act_control_adapter.") else None
                    add_tensor(writer, target, tensor, storage, pool)
                writer.write()
        else:
            tokenizer = verified(root, "google/umt5-xxl/tokenizer.json").read_text()
            writer.add_meta(ARCH + ".tokenizer_json", tokenizer)
            writer.add_meta(ARCH + ".decoder", decoder)
            decoder_file = ("taew2_2.pth", "iris.tae.") if decoder == "tae" else (
                "FantasyDecoder/model.pt", "iris.fantasy.")
            for filename, prefix in (
                ("models_t5_umt5-xxl-enc-bf16.pth", "dreamx.text."),
                ("Wan2.2_VAE.pth", "dreamx.video_vae."),
                decoder_file,
            ):
                state = torch.load(verified(root, filename), map_location="cpu", mmap=True, weights_only=True)
                for name, tensor in component_tensors(state, prefix):
                    add_tensor(writer, name, tensor)
            writer.write()
    write_atomically(output, write)
    print(json.dumps({"path": str(output), "bytes": output.stat().st_size, "sha256": sha256(output)}),
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--component", choices=("dit", "components"), default="dit")
    parser.add_argument("--format", choices=tuple(FILE_TYPES), default="bf16",
                        help="DiT matrix storage, with the released action adapter retained")
    parser.add_argument("--decoder", choices=("tae", "fantasy"), default="tae",
                        help="decoder stored in the component bundle")
    args = parser.parse_args()
    if args.component == "components" and args.format != "bf16":
        parser.error("--format applies to the DiT only")
    if args.component == "dit" and args.decoder != "tae":
        parser.error("--decoder applies to the component bundle only")
    torch.set_num_threads(2)
    convert(args.model_directory, args.output, args.component, args.format, args.decoder)


if __name__ == "__main__":
    main()
