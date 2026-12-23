"""Compare encoded-input Motubrain outputs against the pinned official sampler."""

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ORACLE_COMMIT = "4480684c46293bd875de448d42e8efa349e16699"
SAMPLING = {"solver": "euler", "steps": 30, "video_shift": 6.0, "action_shift": 1.0}
GATES = {
    "f32": {"relative_rmse": 0.0005, "max_abs": 0.003},
    "f16": {"relative_rmse": 0.0005, "max_abs": 0.003},
    "bf16": {"relative_rmse": 0.03, "max_abs": 0.15},
    "quant": {"relative_rmse": 0.05, "max_abs": 0.15},
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    path.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")


def use_official(path):
    sha = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "-C", str(path), "status", "--porcelain"], text=True)
    if sha != ORACLE_COMMIT or status:
        raise ValueError(f"Expected a clean official checkout at {ORACLE_COMMIT}")
    sys.path.insert(0, str(path.resolve()))


def tiny(path, oracle):
    import torch
    from safetensors.torch import save_file

    use_official(oracle)
    from motubrain2.model import ModelConfig, WorldActionModel

    config = dict(video_dim=48, action_dim=55, text_dim=256, width=256, heads=2,
                  depth=3, ffn_dim=256, time_dim=256, mask_embedding=True,
                  video_rope=[32, 48, 48], action_rope=32, rope_base=256.0,
                  action_frequency_scale=0.125, bridge_start=1, bridge_end=3,
                  directional=True, view_count=3, null_text_length=4,
                  feature_dim=256, feature_layers=[1, 2])
    path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1729)
    model = WorldActionModel(ModelConfig(**config))
    # Keep the gates at appreciable magnitude so attention and FFN changes
    # affect the sampled tensors. Use distinguishable learned empty text rows.
    with torch.no_grad():
        model.null_text.normal_()
        for block in model.blocks:
            for stream in block.streams:
                stream.modulation[1].bias.normal_(std=0.2)
    save_file(model.to(torch.bfloat16).state_dict(), path / "model.safetensors")
    write(path / "config.json", config)
    write(path / "sampling.json", SAMPLING)


def layer_fixture(config, request, layers):
    """Retain original block roles, the asymmetric final block and its geometry slots."""
    if (not layers or layers != sorted(set(layers)) or layers[0] < 0
            or layers[-1] != config["depth"] - 1):
        raise ValueError("Choose increasing zero-based layers including the original last layer")
    remap = {index: i for i, index in enumerate(layers)}
    bridge = [i for i, layer in enumerate(layers) if config["bridge_start"] <= layer < config["bridge_end"]]
    if not bridge:
        raise ValueError("The selection needs at least one bridge block")
    slots = [(slot, remap[layer]) for slot, layer in enumerate(config["feature_layers"]) if layer in remap]
    cfg = dict(config, depth=len(layers), bridge_start=bridge[0], bridge_end=bridge[-1] + 1,
               feature_layers=[layer for _, layer in slots], feature_dim=config["feature_dim"] if slots else 0)
    sample = dict(request, features=[request["features"][slot] for slot, _ in slots],
                  features_valid=request.get("features_valid", []) if slots else [])
    return cfg, sample


def save_layers(model, request, directory, layers):
    """Make an isolated test bundle. The production graph always runs all model layers."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    cfg, sample = layer_fixture(read(model / "config.json"), read(request), layers)
    directory.mkdir(parents=True, exist_ok=False)
    remap = {index: i for i, index in enumerate(layers)}
    weights = {}
    with safe_open(model / "model.safetensors", framework="pt", device="cpu") as source:
        for name in source.keys():
            target = name
            if name.startswith("blocks."):
                _, index, parameter = name.split(".", 2)
                if int(index) not in remap:
                    continue
                target = f"blocks.{remap[int(index)]}.{parameter}"
            weights[target] = source.get_tensor(name)
        save_file(weights, directory / "model.safetensors")
    write(directory / "config.json", cfg)
    write(directory / "sampling.json", read(model / "sampling.json"))
    write(directory / "request.json", sample)
    write(directory / "layers.json", layers)


def fixture(config, steps=3, seed=42, empty_text=False):
    rng = np.random.default_rng(seed)
    normal = lambda shape: rng.standard_normal(shape, dtype=np.float32).tolist()
    av = [[i not in (1, 38, 39, 40) for i in range(config["action_dim"])] for _ in range(4)]
    views = [2, 0, 1, 2, 0, 1]  # Exercise row restoration for mixed camera runs.
    return dict(
        video=normal((6, config["video_dim"])),
        video_positions=[[i // 3, 2 * i, 3 * i] for i in range(6)],
        observed=[True, True, True, False, False, False], view_ids=views,
        text=[] if empty_text else normal((3, config["text_dim"])),
        text_valid=[] if empty_text else [True, False, True],
        features=normal((len(config["feature_layers"]), 3, config["feature_dim"])),
        features_valid=[False, True, True], action_valid=av,
        video_noise=normal((6, config["video_dim"])), action_noise=normal((4, config["action_dim"])),
        steps=steps,
    )


def trace_blocks(model, batch):
    """Record the official block outputs with the Rust runtime's key compaction."""
    checkpoints = {}

    def record(_module, _args, streams):
        for stream, tensor in zip(("video", "action", "text"), streams, strict=True):
            if stream == "text" and batch["text"].size(1):
                tensor = tensor[batch["text_valid"]]
            else:
                tensor = tensor[0]
            if tensor.numel():
                name = f"motubrain2.block.{stream}"
                serial = sum(key.startswith(f"{name}:") for key in checkpoints)
                checkpoints[f"{name}:{serial}"] = tensor.detach().float().cpu().numpy().copy()

    handles = [block.register_forward_hook(record) for block in model.blocks]
    return checkpoints, handles


def trace_diff(reference_path, runtime_path):
    with np.load(reference_path) as reference:
        differences = []
        for line in runtime_path.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            if not entry["name"].startswith("motubrain2.block."):
                continue
            key = f'{entry["name"]}:{entry["occurrence"]}'
            expected = reference[key].astype(np.float64)
            actual = np.fromfile(entry["binary_path"], dtype="<f4").reshape(entry["shape"])
            if expected.shape != actual.shape or not np.isfinite(actual).all():
                raise ValueError(f"{key}: shape or finite-value mismatch")
            delta = actual - expected
            differences.append({"checkpoint": key, "layer": entry["layer"],
                                "max_abs": float(np.max(np.abs(delta))),
                                "relative_rmse": float(np.linalg.norm(delta) / max(1e-12, np.linalg.norm(expected)))})
        if len(differences) != len(reference.files):
            raise ValueError(f"Checkpoint count mismatch: {len(differences)}, expected {len(reference.files)}")
        return differences


def sample_noise(video, view_ids, action_shape, seed):
    import torch
    from motubrain2.model.noise import video_noise

    generator = torch.Generator(device="cpu").manual_seed(seed)
    nv = video_noise(video.cpu(), None if view_ids is None else view_ids.cpu(), generator)
    rows, channels = action_shape
    na = torch.randn(channels, rows, generator=generator, dtype=torch.float32).T
    return nv, na


def reference(model_path, request_path, oracle, threads, trace=None):
    import torch

    use_official(oracle)
    from motubrain2.checkpoints.io import load_model
    from motubrain2.inference.sampling import sample, sampling_options

    torch.set_num_threads(threads)
    t_load = time.perf_counter()
    if model_path.is_dir():
        model = load_model(model_path)
        settings = sampling_options(model_path)
    else:
        model, settings = open_gguf_reference(model_path)
    seconds_load = time.perf_counter() - t_load
    req = read(request_path)
    b = {name: torch.tensor(value)[None] for name, value in req.items()
         if name in ("video", "video_positions", "observed", "view_ids", "text",
                     "text_valid", "features", "features_valid", "action_valid")}
    b["text"] = b["text"].reshape(1, -1, model.config.text_dim)
    b["text_valid"] = b["text_valid"].bool()
    if model.config.feature_layers:
        n_features = len(req.get("features_valid", []))
        b["features"] = b["features"].reshape(
            1, len(model.config.feature_layers), n_features, model.config.feature_dim,
        )
        b["features_valid"] = torch.tensor(req.get("features_valid", []), dtype=torch.bool)[None]
    if "video_noise" in req and "action_noise" in req:
        nv = torch.tensor(req["video_noise"], dtype=torch.float32)[None]
        na = torch.tensor(req["action_noise"], dtype=torch.float32)[None]
    else:
        views = b["view_ids"][0] if "view_ids" in b else None
        video, action = sample_noise(b["video"][0], views, b["action_valid"][0].shape, req.get("seed", 0))
        nv, na = video[None], action[None]
    settings["steps"] = req.get("steps", settings["steps"])
    checkpoints, handles = trace_blocks(model, b) if trace else (None, [])
    t = time.perf_counter()
    try:
        video, action = sample(model, b, nv, na, **settings)
    finally:
        for handle in handles:
            handle.remove()
    if trace:
        np.savez(trace, **checkpoints)
    print(json.dumps({"oracle": ORACLE_COMMIT, "torch": torch.__version__, "load_seconds": seconds_load,
                      "sample_seconds": time.perf_counter() - t}), file=sys.stderr)
    return {"video": video[0].tolist(), "action": action[0].tolist()}


def open_gguf_reference(path):
    """Read each encoded tensor with gguf-py and reuse the official math graph.

    For packed formats only the current linear is widened, in a pre-hook.
    The hook is removed with its module. The fallback precision in the
    official graph is F32 for widened model storage other than BF16.
    """
    import gguf
    import torch
    from motubrain2.model import ModelConfig, WorldActionModel

    reader = gguf.GGUFReader(path, mode="c")

    def field(key):
        return reader.fields[key].contents()

    config = ModelConfig(**json.loads(field("motubrain2.config")))
    sampling = json.loads(field("motubrain2.sampling"))
    if field("general.architecture") != "motubrain2" or sampling["solver"] != "euler":
        raise ValueError("Expected a Motubrain Euler model")
    with torch.device("meta"):
        model = WorldActionModel(config)
    bf16 = field("general.file_type") == 32
    tensors = {t.name: t for t in reader.tensors}
    if set(tensors) != set(model.state_dict()):
        raise ValueError("Unexpected tensor inventory in exported GGUF")

    for name, expected in model.state_dict().items():
        entry = tensors[name]
        if tuple(reversed(entry.shape.tolist())) != tuple(expected.shape):
            raise ValueError(f"{name}: exported shape differs from the official model")
        if "." in name:
            parent, attr = name.rsplit(".", 1)
            module = model.get_submodule(parent)
        else:
            module, attr = model, name

        def decode(entry=entry, shape=tuple(expected.shape), bf16=bf16):
            if bf16:
                if entry.tensor_type != gguf.GGMLQuantizationType.BF16:
                    raise ValueError(f"{entry.name}: expected a BF16 tensor")
                return torch.from_numpy(entry.data.view(np.int16)).view(torch.bfloat16).reshape(shape)
            return torch.from_numpy(gguf.dequantize(entry.data, entry.tensor_type).reshape(shape))

        if not bf16 and attr == "weight" and isinstance(module, torch.nn.Linear) and entry.tensor_type != gguf.GGMLQuantizationType.F32:
            def before(layer, args, decode=decode):
                layer.weight = torch.nn.Parameter(decode(), requires_grad=False)

            def after(layer, args, output, expected=expected):
                layer.weight = torch.nn.Parameter(expected, requires_grad=False)

            # Several modules inspect .weight.dtype before their projection.
            module.weight = torch.nn.Parameter(expected.float(), requires_grad=False)
            module.register_forward_pre_hook(before)
            module.register_forward_hook(after, always_call=True)
        elif isinstance(getattr(module, attr), torch.nn.Parameter):
            setattr(module, attr, torch.nn.Parameter(decode(), requires_grad=False))
        else:
            setattr(module, attr, decode())
    return model.eval(), {"sampler": "euler", **{k: sampling[k] for k in ("steps", "video_shift", "action_shift")}}


def metrics(request, expected, actual):
    reports = {}
    for name, mask in [("video", ~np.array(request["observed"])), ("action", np.array(request["action_valid"]))]:
        a, b = np.asarray(expected[name], dtype=np.float64), np.asarray(actual[name], dtype=np.float64)
        if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError(f"{name}: shape mismatch or non-finite output")
        constrained = np.asarray(request["video"], dtype=np.float32)[~mask] if name == "video" else 0.0
        exact = bool(np.all(a[~mask].astype(np.float32) == constrained) and np.all(b[~mask].astype(np.float32) == constrained))
        a, b = a[mask].ravel(), b[mask].ravel()
        error = a - b
        norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
        reports[name] = dict(
            max_abs=float(np.max(np.abs(error), initial=0.0)),
            rmse=float(np.linalg.norm(error) / math.sqrt(max(1, a.size))),
            relative_rmse=float(np.linalg.norm(error) / max(1e-12, norm_a)),
            cosine=float(np.dot(a, b) / (norm_a * norm_b)) if norm_a * norm_b else None,
            constraints_exact=exact, compared=int(a.size),
        )
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    gen = commands.add_parser("tiny")
    gen.add_argument("directory", type=Path)
    gen.add_argument("--official", type=Path, required=True)
    layers = commands.add_parser("layers", help="Select original blocks for a bounded cache test")
    layers.add_argument("model", type=Path)
    layers.add_argument("request", type=Path)
    layers.add_argument("directory", type=Path)
    layers.add_argument("layers", type=int, nargs="+", help="Ascending block IDs ending with the final block")
    inp = commands.add_parser("input")
    inp.add_argument("config", type=Path)
    inp.add_argument("output", type=Path)
    inp.add_argument("--steps", type=int, default=3)
    inp.add_argument("--empty-text", action="store_true")
    ref = commands.add_parser("reference")
    ref.add_argument("model", type=Path)
    ref.add_argument("request", type=Path)
    ref.add_argument("output", type=Path)
    ref.add_argument("--threads", type=int, default=4)
    ref.add_argument("--trace", type=Path, help="Write official block checkpoints to a .npz")
    ref.add_argument("--official", type=Path, required=True)
    cmp = commands.add_parser("compare")
    cmp.add_argument("request", type=Path)
    cmp.add_argument("expected", type=Path)
    cmp.add_argument("actual", type=Path)
    cmp.add_argument("--gate", choices=GATES)
    trace = commands.add_parser("trace-diff")
    trace.add_argument("reference", type=Path)
    trace.add_argument("runtime", type=Path)
    args = parser.parse_args()
    if args.mode == "tiny":
        tiny(args.directory, args.official)
    elif args.mode == "layers":
        save_layers(args.model, args.request, args.directory, args.layers)
    elif args.mode == "input":
        write(args.output, fixture(read(args.config), args.steps, empty_text=args.empty_text))
    elif args.mode == "reference":
        write(args.output, reference(args.model, args.request, args.official, args.threads, args.trace))
    elif args.mode == "trace-diff":
        print(json.dumps(trace_diff(args.reference, args.runtime), indent=2))
    else:
        report = metrics(read(args.request), read(args.expected), read(args.actual))
        print(json.dumps(report, indent=2))
        if args.gate and not all(
            result["constraints_exact"] and all(result[key] <= limit for key, limit in GATES[args.gate].items())
            for result in report.values()
        ):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
