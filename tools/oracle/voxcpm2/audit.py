"""Independently inspect all nine exports with gguf-py and the source inventories."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct

import gguf
import numpy as np
import torch


FORMATS = {"BF16": 32, "F32": 0, "F16": 1, "Q8_0": 7, "Q4_0": 2, "Q4_1": 3,
           "Q4_K": 14, "Q5_K": 16, "Q6_K": 18}
PIN = Path(__file__).with_name("sources.json")


def identity(path):
    with path.open("rb") as source:
        return {"bytes": path.stat().st_size, "sha256": hashlib.file_digest(source, "sha256").hexdigest()}


def inventory(root):
    with (root / "model.safetensors").open("rb") as source:
        size, = struct.unpack("<Q", source.read(8))
        header = json.loads(source.read(size))
    header.pop("__metadata__", None)
    assert len(header) == 577 and {entry["dtype"] for entry in header.values()} == {"BF16"}
    network = {k: tuple(v["shape"]) for k, v in header.items()}
    vae = torch.load(root / "audiovae.pth", map_location="cpu", mmap=True, weights_only=True)
    vae = vae.get("state_dict", vae)
    assert len(vae) == 312 and vae["decoder.sr_bin_boundaries"].tolist() == [20000, 30000, 40000]
    codec = {"audio_vae." + k.removesuffix("_v") if k.endswith(".weight_v") else "audio_vae." + k:
             tuple(t.shape) for k, t in vae.items()
             if k != "decoder.sr_bin_boundaries" and not k.startswith("encoder.fc_logvar.")
             and not k.endswith(".weight_g")}
    assert len(codec) == 233
    return network, codec, size + 8, header


def audit(root, fmt, network, codec, offset, header):
    path = root / f"VoxCPM2-{fmt}.gguf"
    reader = gguf.GGUFReader(path)
    for k, expected in {
        "general.architecture": "voxcpm2", "general.file_type": FORMATS[fmt],
        "voxcpm2.converter_version": 1, "voxcpm2.format": fmt.lower(),
        **{f"voxcpm2.{name}.json": (root / f"{name}.json").read_text()
           for name in ("config", "tokenizer", "tokenizer_config")},
    }.items():
        field = reader.get_field(k)
        assert field.contents() == expected, (fmt, k)
        assert field.types == [gguf.GGUFValueType.UINT32 if isinstance(expected, int)
                               else gguf.GGUFValueType.STRING]
    expected = network | codec
    assert len(reader.tensors) == len(expected)
    counts = Counter()
    projections = changes = 0
    layout = []
    with (root / "model.safetensors").open("rb") as src:
        for tensor in reader.tensors:
            name = tensor.name
            shape = expected.pop(name)
            assert tuple(tensor.shape[::-1]) == shape, name
            if name in codec:
                storage = "F32"
            elif ".layers." in name and len(shape) == 2:
                projections += 1
                storage = fmt
            else:
                storage = "F32" if fmt == "F32" else "BF16"
            assert tensor.tensor_type.name == storage, (name, storage, tensor.tensor_type)
            counts[storage] += 1
            layout.append([name, list(shape), storage])
            # Distinguish widening, exact F16 copies and any F16 underflow.
            if name in network and not fmt.startswith("Q"):
                start, end = header[name]["data_offsets"]
                src.seek(start + offset)
                raw = np.frombuffer(src.read(end - start), dtype="<u2")
                if storage == "BF16":
                    assert np.array_equal(raw, tensor.data.view("<u2").reshape(-1))
                else:
                    original = (raw.astype("<u4") << 16).view("<f4")
                    decoded = tensor.data.reshape(-1)
                    assert np.array_equal(original.astype(decoded.dtype), decoded), name
                    changes += int(np.count_nonzero(original != decoded))
    assert not expected and projections == 420
    return {**identity(path), "tensors": counts, "layout_sha256": hashlib.sha256(
        json.dumps(sorted(layout)).encode()).hexdigest(),
        "changed_values_vs_source": None if fmt.startswith("Q") else changes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/VoxCPM2"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.checkpoint
    for name, expected in json.loads(PIN.read_text())["files"].items():
        assert identity(root / name) == expected, name
    tensors = inventory(root)
    report = {}
    for fmt in FORMATS:
        report[fmt] = audit(root, fmt, *tensors)
        print(fmt, report[fmt], flush=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
