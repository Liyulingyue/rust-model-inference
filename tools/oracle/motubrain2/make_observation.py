"""Generate the synthetic three-camera Astribot S1 fixture."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cameras = [
        ("head_camera", 240, 320),
        ("left_camera", 120, 160),
        ("right_camera", 120, 160),
    ]
    images = []
    for index, (name, height, width) in enumerate(cameras):
        y, x = np.indices((height, width), dtype=np.int32)
        red = (x + 2 * y + 37 * index) % 256
        green = (3 * x + y + 71 * index) % 256
        blue = (((x // 16) ^ (y // 12)) * 19 + 101 * index) % 256
        image = np.stack((red, green, blue), axis=-1).astype(np.uint8)
        path = args.output / f"{name}.png"
        Image.fromarray(image).save(path)
        images.append(path)
    # Wire order: torso pose, head joints, left pose/gripper, right pose/gripper.
    state = [
        0.0, 0.0, 0.0, 0, 0, 0, 1,
        0.1, -0.2,
        1.0, 2.0, 3.0, 0, 0, 0, 1, 0.02,
        4.0, 5.0, 6.0, 0, 0, 0, 1, 0.01,
    ]
    extrinsic = [[0, -1, 0, 0.1], [1, 0, 0, 0.2], [0, 0, 1, 0.3], [0, 0, 0, 1]]
    sampling = json.loads((args.bundle / "sampling.json").read_bytes())
    profile = sampling["io_contract"]["embodiments"]["astribot_s1"]
    observation = {
        "instruction": profile["prompt_example"]["instruction"],
        "cameras": {name: [f"{name}.png"] for name, _, _ in cameras},
        "state": state,
        "camera_extrinsic": extrinsic,
    }
    path = args.output / "observation.json"
    path.write_text(json.dumps(observation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for fixture in sorted([*images, path]):
        print(fixture.name, hashlib.sha256(fixture.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
