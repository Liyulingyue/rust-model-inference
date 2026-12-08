"""Convert the Kandinsky ImageSR 2.0 transformer to GGUF. Keep the original VAE."""

import argparse
import json
import os
import tempfile
from pathlib import Path

from tools.converter.utils.gguf import (
    GGML_BF16, GGML_F16, GGML_F32, GgufWriter, _tensor_nbytes, bf16_to_f32,
    open_safetensors,
)
from tools.converter.utils.quantize_gguf import BLOCK_FORMATS, FILE_TYPES, quantize_tensor

ARCH = "kandinsky-imagesr"
DTYPES = {"BF16": GGML_BF16, "F16": GGML_F16, "F32": GGML_F32}


def payload(tensors, name, target_format):
    info = tensors.header[name]
    source_type = DTYPES[info["dtype"]]
    dims = tuple(info["shape"][::-1])
    start, end = info["data_offsets"]
    if not 0 <= start < end <= tensors.file_size - tensors.data_offset:
        raise ValueError(f"{name} has an invalid safetensors range")
    if end - start != _tensor_nbytes(source_type, dims):
        raise ValueError(f"{name} does not match its safetensors shape")
    # The release quantizes only the repeated attention and FFN matrices.
    matrix = name.startswith("visual_transformer_blocks.") and name.endswith(".weight") and len(dims) == 2
    if matrix and target_format == "f32":
        kind = GGML_F32
    elif matrix:
        block, kind = BLOCK_FORMATS[target_format]
        if dims[0] % block:
            raise ValueError(f"{name}: width {dims[0]} does not align to {target_format}")
    else:
        kind = source_type
    if kind != source_type and source_type != GGML_BF16:
        raise ValueError(f"{name}: expected the released BF16 projection")

    def chunks():
        with tensors.path.open("rb") as source:
            source.seek(tensors.data_offset + start)
            if kind == source_type:
                for offset in range(start, end, 4 << 20):
                    size = min(4 << 20, end - offset)
                    data = source.read(size)
                    if len(data) != size:
                        raise ValueError(f"Truncated tensor {name}")
                    yield data
                return
            for first_row in range(0, dims[1], 128):
                rows = min(128, dims[1] - first_row)
                size = dims[0] * rows * 2
                raw = source.read(size)
                if len(raw) != size:
                    raise ValueError(f"Truncated tensor {name}")
                if kind == GGML_F32:
                    yield bf16_to_f32(raw)
                else:
                    converted_type, converted = quantize_tensor(
                        name, raw, source_type, (dims[0], rows), target_format,
                    )
                    if converted_type != kind:
                        raise ValueError(f"{name}: converter selected the wrong tensor type")
                    yield converted
    return kind, dims, chunks


def convert(bundle, output, target_format):
    root = bundle / "transformer"
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if (config.get("_class_name") != "KandinskyImageSRBakedTransformer3DModel"
            or config.get("baked_visual_modulation") is not True):
        raise ValueError("Expected the released baked Kandinsky ImageSR 2.0 transformer")
    tensors = open_safetensors(root / "diffusion_pytorch_model.safetensors")
    names = sorted(set(tensors.header) - {"__metadata__"})
    if len(names) != 707:
        raise ValueError("Expected the 707-tensor ImageSR 2.0 inventory")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as stage:
        writer = GgufWriter(Path(stage) / output.name)
        writer.add_meta("general.architecture", ARCH)
        writer.add_meta("general.name", "Kandinsky ImageSR 2.0 transformer")
        writer.add_meta("general.file_type", FILE_TYPES[target_format])
        writer.add_meta(f"{ARCH}.transformer_config", json.dumps(
            {k: v for k, v in config.items() if not k.startswith("_")}, sort_keys=True,
        ))
        for name in names:
            kind, dims, chunks = payload(tensors, name, target_format)
            writer.add_tensor_chunks(name, kind, dims, _tensor_nbytes(kind, dims), chunks)
        writer.write()
        os.link(writer.path, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--format", dest="target_format", choices=FILE_TYPES, default="bf16")
    args = parser.parse_args()
    if args.output.suffix != ".gguf":
        parser.error("output must have a .gguf extension")
    convert(args.bundle, args.output, args.target_format)


if __name__ == "__main__":
    main()
