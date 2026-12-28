"""Verify a local ModelScope checkout and produce the real-prefix header fixture."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from struct import unpack


def verify(directory, manifest, *, headers_only=False):
    index = json.loads((directory / "model.safetensors.index.json").read_text())
    tensors = {}
    size = 0
    for name, meta in manifest["files"].items():
        path = directory / name
        if path.stat().st_size != meta["bytes"]:
            raise ValueError(f"{name}: size mismatch")
        with path.open("rb") as f:
            if not headers_only or name.endswith(".json"):
                if hashlib.file_digest(f, "sha256").hexdigest() != meta["sha256"]:
                    raise ValueError(f"{name}: SHA256 mismatch")
                f.seek(0)
            if not name.endswith(".safetensors"):
                continue
            length, = unpack("<Q", f.read(8))
            if length > 100 * 1024 * 1024:
                raise ValueError(f"{name}: oversized header")
            header = json.loads(f.read(length))
        header.pop("__metadata__", None)
        end = 0
        for key, spec in sorted(header.items(), key=lambda item: item[1]["data_offsets"][0]):
            if key in tensors or index["weight_map"].get(key) != name:
                raise ValueError(f"{name}: index mismatch for {key}")
            start, stop = spec["data_offsets"]
            if start != end or stop <= start:
                raise ValueError(f"{key}: invalid offsets")
            end = stop
            tensors[key] = spec
        if end + 8 + length != meta["bytes"]:
            raise ValueError(f"{name}: invalid payload length")
        size += end
    if tensors.keys() != index["weight_map"].keys() or size != index["metadata"]["total_size"]:
        raise ValueError("incomplete or inconsistent checkpoint")
    return tensors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, default=Path("models/drama-3"), nargs="?")
    parser.add_argument("--headers-only", action="store_true",
                        help="skip hashes of non-JSON files already verified during download")
    args = parser.parse_args()
    manifest = json.loads(Path(__file__).with_name("sources.json").read_text())
    tensors = verify(args.directory, manifest, headers_only=args.headers_only)
    output = Path("target/drama3/headers.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(tensors))
    print("headers-only" if args.headers_only else "SHA256 + headers",
          len(tensors), Counter(t["dtype"] for t in tensors.values()))


if __name__ == "__main__":
    main()
