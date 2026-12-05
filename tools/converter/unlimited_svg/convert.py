"""Export the original Unlimited-SVG safetensors as a self-contained GGUF."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

from tools.converter.unlimited_ocr.convert import DTYPES, chunks, sources
from tools.converter.utils import gguf
from tools.converter.utils.quantize_gguf import BLOCK_FORMATS, FILE_TYPES

WEIGHT_FILE = "model-00001-of-000001.safetensors"
ARCH = "unlimited-svg"


def weight_type(name, info, kind):
    original, _ = DTYPES[info["dtype"]]
    if original == gguf.GGML_I64:
        return original
    if kind == "f32":
        return gguf.GGML_F32
    block, target = BLOCK_FORMATS[kind]
    if block == 1:
        return target
    shape = info["shape"]
    if (len(shape) == 2 and name.endswith(".weight") and "pos" not in name
            and not name.endswith(".mlp.gate.weight") and shape[-1] % block == 0):
        return target
    return original


def convert(model_dir, output, kind):
    if output.exists():
        raise FileExistsError(output)
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if (config.get("model_type") != "deepseek_vl_v2"
            or config.get("architectures", [])[:1] != ["UnlimitedSVGForCausalLM"]):
        raise ValueError("expected the original Unlimited-SVG configuration")
    tokenizer = (model_dir / "tokenizer.json").read_text(encoding="utf-8")
    json.loads(tokenizer)
    shards = list(sources(model_dir))
    if [source.path.name for source in shards] != [WEIGHT_FILE]:
        raise ValueError(f"expected Unlimited-SVG shard {WEIGHT_FILE}")
    source = shards[0]
    index = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    if set(index["weight_map"]) != set(source.header) - {"__metadata__"}:
        raise ValueError("Unlimited-SVG index and safetensors inventory disagree")
    writer = gguf.GgufWriter(output)
    writer.add_meta("general.architecture", ARCH)
    writer.add_meta("general.name", "Unlimited-SVG")
    writer.add_meta("general.file_type", FILE_TYPES[kind])
    writer.add_meta("unlimited_svg.config", json.dumps(config))
    writer.add_meta("unlimited_svg.tokenizer_json", tokenizer)
    with source.path.open("rb") as stream:
        writer.add_meta("unlimited_svg.source_sha256", hashlib.file_digest(stream, "sha256").hexdigest())
    for name, info in source.header.items():
        if name == "__metadata__":
            continue
        code = weight_type(name, info, kind)
        dims = gguf.gguf_dims(tuple(info["shape"]))
        writer.add_tensor_chunks(name, code, dims, gguf._tensor_nbytes(code, dims),
                                 lambda name=name, code=code: chunks(source, name, code))
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=output.name + ".", suffix=".partial", dir=output.parent)
    os.close(fd)
    writer.path = Path(temporary)
    try:
        writer.write()
        os.link(temporary, output)
    finally:
        writer.path.unlink(missing_ok=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--type", choices=FILE_TYPES, default="bf16")
    args = parser.parse_args()
    print(convert(args.model_dir, args.output, args.type))
