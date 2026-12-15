"""Encode recorded Astribot S1 observations and decode Motubrain Base predictions."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace


# Shared by the Rust CLI reader and HTTP route.
MAX_REQUEST_BYTES = 384 * 1024 * 1024


def local_file(path, flag):
    if not path.is_file():
        raise ValueError(f"{flag} requires a local file at {path}")
    return path


def local_directory(path, flag):
    if not path.is_dir():
        raise ValueError(f"{flag} requires a local directory at {path}")
    return path.resolve()


def verified_json(directory, asset):
    relative = Path(asset["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Invalid bundle asset path {relative}")
    path = directory / relative
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != asset["sha256"]:
        raise ValueError(f"SHA256 mismatch for {path}")
    return path, json.loads(data)


def load_bundle(directory):
    from motubrain2.checkpoints.io import split_config
    from motubrain2.data.robot import RobotActionProfile
    from motubrain2.model import ModelConfig

    config, _ = split_config(json.loads((directory / "config.json").read_bytes()))
    config = ModelConfig(**config)
    sampling = json.loads((directory / "sampling.json").read_bytes())
    contract = sampling["io_contract"]
    if (sampling["solver"] != "euler" or contract["schema_version"] != 1
            or contract["model_dim"] != config.action_dim):
        raise ValueError("Expected a Motubrain Base Euler bundle with an Astribot S1 I/O contract")
    spec = contract["embodiments"]["astribot_s1"]
    profile_path, profile = verified_json(directory, spec["profile"])
    stats_path, stats = verified_json(directory, spec["action_stats"])
    declared = profile["action"]["normalization"]
    if (not isinstance(declared, str) or (profile_path.parent / declared).resolve() != stats_path.resolve()
            or "file" in stats):
        raise ValueError("The profile must reference the standalone statistics in the I/O contract")
    profile["action"]["normalization"] = stats
    actions = RobotActionProfile(profile["action"], config.action_dim, base_dir=profile_path.parent)
    if (actions.wire_dim != spec["wire_state_dim"] or actions.wire_dim != spec["wire_action_dim"]
            or profile["action_steps"] != spec["action_steps"]
            or actions.active.tolist() != spec["model_action_mask"]):
        raise ValueError("The Astribot S1 profile does not match the I/O contract")
    return config, profile, spec, actions


def observation_pose(record, profile, wire_dim):
    from motubrain2.data.raw import RawProcessor

    if not isinstance(record, dict):
        raise ValueError("Expected an observation JSON object")
    pose = RawProcessor.pose(record)
    state = pose.get("state")
    if state is None or state.shape != (wire_dim,) or not state.isfinite().all():
        raise ValueError(f"The observation needs a finite state vector of length {wire_dim}")
    if any(field["kind"] == "eef_camera" for field in profile["action"]["fields"]):
        camera = pose.get("camera_extrinsic")
        if camera is None or camera.shape != (4, 4) or not camera.isfinite().all():
            raise ValueError("The observation needs a finite 4x4 camera_extrinsic transform")
    return pose


def encoder_options(args, needs_geometry):
    if args.wan.suffix == ".pth":
        wan = local_file(args.wan, "--wan")
        if args.wan_config is None:
            raise ValueError("Original Wan .pth weights require a local --wan-config directory")
        wan_config = local_directory(args.wan_config, "--wan-config")
        local_file(wan_config / "config.json", "--wan-config")
    else:
        wan = local_directory(args.wan, "--wan")
        local_file(wan / "config.json", "--wan")
        if args.wan_config is not None:
            raise ValueError("Use --wan-config only with original Wan .pth weights")
        wan_config = None

    text = local_directory(args.text_encoder, "--text-encoder")
    local_file(text / "config.json", "--text-encoder")
    index = text / "model.safetensors.index.json"
    if not (text / "model.safetensors").is_file() and index.is_file():
        shard_paths = {Path(name) for name in json.loads(index.read_bytes())["weight_map"].values()}
        if not shard_paths or any(p.is_absolute() or ".." in p.parts for p in shard_paths):
            raise ValueError("Invalid local --text-encoder safetensors shard index")
        for shard in sorted(shard_paths):
            local_file(text / shard, "--text-encoder")
    else:
        local_file(text / "model.safetensors", "--text-encoder")

    da3 = None
    if needs_geometry != (args.da3 is not None):
        raise ValueError("Supply a local --da3 directory when the bundle uses geometry features")
    if args.da3 is not None:
        da3 = local_directory(args.da3, "--da3")
        local_file(da3 / "config.json", "--da3")
        local_file(da3 / "model.safetensors", "--da3")
    return SimpleNamespace(wan=wan, wan_subfolder=None, wan_config=wan_config,
                           text_encoder=text, da3=da3, device=args.device,
                           encoder_device=None, encoder_offload=False)


def encode(args, record, config, profile, spec):
    from motubrain2.data.raw import RawProcessor, read_observation

    options = encoder_options(args, bool(config.feature_layers))
    prompt = record.get("instruction")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("The observation needs a nonempty instruction")
    template = spec["prompt_template"]
    if not isinstance(template, str) or template.count("{instruction}") != 1:
        raise ValueError("The I/O contract needs one instruction placeholder")
    processor = RawProcessor.from_options(config, options, selected_profile=(profile, args.bundle))
    observation = read_observation(
        {**record, "instruction": template.format(instruction=prompt)},
        args.observation.parent.resolve(),
        processor.sparse_history,
    )
    tensors = processor.encode(observation)
    if not config.view_count:
        tensors.pop("view_ids", None)
    # Match the row limits of both Rust request entry points.
    if (any(len(tensors[key]) > 4096 for key in ("video", "text"))
            or len(tensors.get("features_valid", ())) > 4096
            or len(tensors["action_valid"]) > 256):
        raise ValueError("Encoded observation exceeds the Rust request row limits")
    if args.seed is not None:
        tensors["seed"] = args.seed
    if args.noise_seed is not None:
        if __package__:
            from .compare import sample_noise
        else:
            from compare import sample_noise
        tensors["video_noise"], tensors["action_noise"] = sample_noise(
            tensors["video"], tensors.get("view_ids"), tensors["action_valid"].shape, args.noise_seed,
        )
    if args.steps is not None:
        tensors["steps"] = args.steps
    return tensors


def json_array(array):
    """Yield JSON one F32 row at a time instead of widening the whole tensor."""
    if array.ndim == 1:
        if array.dtype.kind == "f":
            def number(value):
                if value == 0 and math.copysign(1, value) < 0:
                    return "-0.0"
                return format(value, ".9g")

            yield "[" + ",".join(map(number, array.tolist())) + "]"
        else:
            yield json.dumps(array.tolist(), separators=(",", ":"))
    else:
        yield "["
        for i, row in enumerate(array):
            if i:
                yield ","
            yield from json_array(row)
        yield "]"


def request_chunks(request):
    yield "{"
    for i, (name, value) in enumerate(request.items()):
        if i:
            yield ","
        yield json.dumps(name) + ":"
        if isinstance(value, int):
            yield str(value)
        else:
            tensor = value.detach().cpu()
            if tensor.is_floating_point():
                tensor = tensor.float()
                if not tensor.isfinite().all():
                    raise ValueError(f"{name} contains non-finite encoder values")
            yield from json_array(tensor.numpy())
    yield "}\n"


def write_request(path, request):
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".motubrain-request-") as directory:
        staged = Path(directory) / "encoded.json"
        count = 0
        with staged.open("w", encoding="ascii", newline="\n") as stream:
            for chunk in request_chunks(request):
                count += len(chunk)
                if count > MAX_REQUEST_BYTES:
                    raise ValueError("Encoded request size exceeds the Rust limit of 384 MiB")
                stream.write(chunk)
        staged.replace(path)


def decode(prediction, config, profile, actions, pose):
    import torch

    rows = prediction["action"]
    valid = actions.valid_mask(profile["action_steps"])
    message = f"Expected {valid.shape[0]} rows of {config.action_dim} finite action values"
    if (not isinstance(rows, list) or len(rows) != valid.shape[0]
            or any(not isinstance(row, list) or len(row) != config.action_dim
                   or any(type(x) not in (int, float) for x in row) for row in rows)):
        raise ValueError(message)
    action = torch.tensor(rows, dtype=torch.float32)
    if not action.isfinite().all():
        raise ValueError(message)
    decoded, decoded_valid = actions.decode(action, valid, **pose)
    return {"decoded_action": decoded.tolist(), "decoded_valid": decoded_valid.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    enc = commands.add_parser("encode", help="Write a request JSON for Rust CLI or POST /v1/world/actions")
    dec = commands.add_parser("decode", help="Write decoded_action and decoded_valid JSON")
    for command in (enc, dec):
        command.add_argument("observation", type=Path, help="Recorded observation JSON with raw task text")
        if command is dec:
            command.add_argument("prediction", type=Path, help="Prediction JSON from the Rust CLI or HTTP endpoint")
        command.add_argument("output", type=Path, help="Output JSON path")
        command.add_argument("--official", required=True, type=Path, help="Clean checkout at the oracle commit")
        command.add_argument("--bundle", required=True, type=Path, help="Local release config, sampling, profile and statistics")
    enc.add_argument("--wan", type=Path, required=True, help="Local Wan VAE directory or original .pth file")
    enc.add_argument("--wan-config", type=Path, help="Local Diffusers VAE configuration for .pth weights")
    enc.add_argument("--text-encoder", type=Path, required=True, help="Local T5Gemma tokenizer and safetensors")
    enc.add_argument("--da3", type=Path, help="Local DA3 geometry encoder directory")
    enc.add_argument("--device", default="cpu", help="Torch device for the frozen encoders")
    noise = enc.add_mutually_exclusive_group()
    noise.add_argument("--seed", type=int, help="Optional Rust sampler seed")
    noise.add_argument("--noise-seed", type=int, help="Embed both official CPU noise arrays for exact replay inputs")
    enc.add_argument("--steps", type=int, help="Optional Rust sampler step count")
    args = parser.parse_args()

    # Keep caches and git's optional index refresh out of the oracle checkout.
    sys.dont_write_bytecode = True
    os.environ.update(HF_HUB_OFFLINE="1", GIT_OPTIONAL_LOCKS="0")

    try:
        if __package__:
            from .compare import read, use_official, write
        else:
            from compare import read, use_official, write

        use_official(local_directory(args.official, "--official"))
        config, profile, spec, actions = load_bundle(local_directory(args.bundle, "--bundle"))
        record = read(args.observation)
        pose = observation_pose(record, profile, actions.wire_dim)
        if args.mode == "encode":
            for seed in (args.seed, args.noise_seed):
                if seed is not None and not 0 <= seed < 2**64:
                    raise ValueError("Noise seed must fit an unsigned 64-bit integer")
            if args.steps is not None and not 1 <= args.steps <= 128:
                raise ValueError("--steps must be between 1 and 128")
            write_request(args.output, encode(args, record, config, profile, spec))
        else:
            result = decode(read(args.prediction), config, profile, actions, pose)
            write(args.output, result)
    except (ImportError, KeyError, OSError, OverflowError, RuntimeError, TypeError, ValueError,
            subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
