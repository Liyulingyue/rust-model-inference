"""Build the fixture for the ignored native DA3 geometry parity test."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

DA3_REVISION = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("official", "da3-source", "model", "profile", "observation", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="reuse the DA3 safetensors from the same inputs")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    import torch
    from PIL import Image
    from safetensors.torch import load_file, save_file
    from compare import use_official

    use_official(args.official)
    sha = subprocess.check_output(["git", "-C", args.da3_source, "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "-C", args.da3_source, "status", "--porcelain"], text=True)
    if sha != DA3_REVISION or status:
        parser.error(f"Expected a clean DA3 checkout at {DA3_REVISION}")
    sys.path.insert(0, str(args.da3_source.resolve() / "src"))
    from motubrain2.data.raw import read_observation
    from motubrain2.data.robot import prepare_views
    from motubrain2.model.geometry import DA3Encoder

    torch.set_num_threads(args.threads)
    profile = json.loads(args.profile.read_text())
    observation = read_observation(json.loads(args.observation.read_text()), args.observation.parent)
    _, clips = prepare_views(observation["cameras"], profile["views"])
    if (
        len(clips) != 3
        or profile["geometry_size"] != [280, 504]
        or profile["geometry_layers"] != list(range(10, 25, 2))
    ):
        parser.error("Expected the Astribot three-view DA3 profile")
    observed_index = 4 * (profile.get("observed_frames", 1) - 1)
    frames = [clip[observed_index] for clip in clips]
    args.output.mkdir(exist_ok=True, parents=True)
    views = []
    for index, (frame, view) in enumerate(zip(frames, profile["views"], strict=True)):
        path = args.output / f"{index}.png"
        Image.fromarray(frame.permute(1, 2, 0).numpy()).save(path)
        views.append({"name": view["name"], "shape": [1, *frame.shape],
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    if args.reference:
        features = load_file(args.reference)
    else:
        encoder = DA3Encoder.from_pretrained(
            args.model, profile["geometry_layers"], device="cpu", dtype=torch.float32,
            image_size=profile["geometry_size"], local_files_only=True,
        )
        features = encoder.encode(frames)
    assert features["features"].shape == (8, 2160, 1024)
    assert features["features"].dtype == torch.float32
    assert features["features_valid"].shape == (2160,) and features["features_valid"].all()
    save_file({"features": features["features"]}, args.output / "features.safetensors")
    (args.output / "views.json").write_text(json.dumps(views, indent=2) + "\n")


if __name__ == "__main__":
    main()
