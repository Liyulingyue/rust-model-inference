"""Generate an Astribot S1 native fixture and compare CLI and HTTP against the pinned oracle."""

import argparse
import base64
import hashlib
import http.client
import io
import json
import math
import mmap
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

if __package__:
    from .compare import GATES, SAMPLING, read, write
    from .smoke import BIN_DIR, HOST, TRANSPORT_GATE, UNRELATED, WORLD_ACTION
    from .smoke import compute_trace, http_request, run_cli, wait_for_server
else:
    from compare import GATES, SAMPLING, read, write
    from smoke import BIN_DIR, HOST, TRANSPORT_GATE, UNRELATED, WORLD_ACTION
    from smoke import compute_trace, http_request, run_cli, wait_for_server


CAMERAS = ("head_camera", "left_camera", "right_camera")
CONTROLS = {"video_noise", "action_noise", "steps", "seed"}
METADATA = ("video_positions", "view_ids", "observed", "action_valid", "text_valid", "features_valid")
METADATA_ENV = "RMI_MOTUBRAIN_OBSERVATION_METADATA"
WAN_GATE = {"relative_rmse": 5e-4, "max_abs": 0.003}
DECODER_GATE = {"max_abs": 1e-5}
PNG_GATE = {"max_abs": 1, "rmse": 0.25}
KEY = re.compile(rb'\s*"([a-z_]+)"\s*:\s*')
DELIMITER = re.compile(rb"\s*([,}])")
END = re.compile(rb"\s*\Z")
ARRAY_EDGE = re.compile(rb"[\[\]]")
SCALAR = re.compile(rb"(?:[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null)")


def read_encoded(path, fields=CONTROLS):
    """Read selected fields from the numeric JSON written by the offline fixture tool.

    Map the fixture and skip unneeded arrays. The released geometry feature
    array alone contains over 17 million entries.
    """
    result = {}
    with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
        start = re.match(rb"\s*\{", data)
        if start is None:
            raise ValueError("Encoded fixture must be a JSON object")
        cursor = start.end()
        seen = set()
        while field := KEY.match(data, cursor):
            name = field[1].decode("ascii")
            if name in seen:
                raise ValueError(f"Duplicate encoded fixture field {name}")
            seen.add(name)
            begin = field.end()
            cursor = begin
            if data[cursor:cursor + 1] == b"[":
                depth = 0
                for edge in ARRAY_EDGE.finditer(data, cursor):
                    depth += 1 if edge[0] == b"[" else -1
                    if depth == 0:
                        cursor = edge.end()
                        break
            elif scalar := SCALAR.match(data, cursor):
                cursor = scalar.end()
            delimiter = DELIMITER.match(data, cursor)
            if cursor == begin or delimiter is None:
                raise ValueError(f"Invalid numeric fixture field {name}")
            if name in fields:
                result[name] = json.loads(data[begin:cursor])
            cursor = delimiter.end()
            if delimiter[1] == b"}":
                if END.match(data, cursor) is None:
                    raise ValueError("Trailing data in encoded fixture")
                return result
    raise ValueError("Incomplete encoded fixture object")


def finite_matrix(rows, shape, name):
    values = np.asarray(rows, dtype=object)
    if values.shape != shape or any(type(value) not in (float, int) for value in values.flat):
        raise ValueError(f"{name} must have shape {shape} and contain numbers")
    with np.errstate(over="ignore"):
        converted = values.astype(np.float32)
    if not np.isfinite(converted).all():
        raise ValueError(f"{name} must contain finite F32 values")
    return converted


def make_request(record, directory, encoded, steps, decode_video):
    if encoded.get("seed") is not None or not {"video_noise", "action_noise"} <= encoded.keys():
        raise ValueError("Encoded fixture must contain both explicit noise arrays")
    for key in ("video_noise", "action_noise"):
        shape = np.asarray(encoded[key], dtype=object).shape
        if len(shape) != 2 or 0 in shape:
            raise ValueError(f"{key} must be a nonempty matrix")
        finite_matrix(encoded[key], shape, key)
    if steps is None:
        steps = encoded.get("steps")
    if steps is not None and (type(steps) is not int or not 1 <= steps <= 128):
        raise ValueError("steps must be an integer from 1 to 128")

    cameras = record["cameras"]
    if cameras.keys() != set(CAMERAS):
        raise ValueError("Fixture must include the three Astribot cameras")
    frames = {}
    for camera in CAMERAS:
        clip = cameras[camera]
        if not isinstance(clip, list) or len(clip) != 1 or not isinstance(clip[0], str):
            raise ValueError(f"Fixture {camera} must name one local image")
        path = Path(clip[0])
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Fixture {camera} image path must be local to the observation")
        with (directory / path).open("rb") as file:
            frame = file.read(8 * 1024 * 1024 + 1)
        if not 0 < len(frame) <= 8 * 1024 * 1024:
            raise ValueError(f"Fixture {camera} image must contain at most 8 MiB")
        frames[camera] = base64.b64encode(frame).decode("ascii")
    observation = {name: record[name] for name in ("instruction", "state", "camera_extrinsic")}
    observation.update(cameras=frames, decode_video=decode_video)
    request = {"observation": observation,
               "video_noise": encoded["video_noise"], "action_noise": encoded["action_noise"]}
    if steps is not None:
        request["steps"] = steps
    return request


def difference(expected, actual, limits):
    lhs = np.asarray(expected, dtype=np.float64).ravel()
    rhs = np.asarray(actual, dtype=np.float64).ravel()
    if not lhs.size or lhs.shape != rhs.shape:
        raise ValueError("Expected equal, nonempty comparison vectors")
    error = rhs - lhs
    norm = np.linalg.norm(error)
    norm_lhs = np.linalg.norm(lhs)
    norm_rhs = np.linalg.norm(rhs)
    metrics = dict(
        max_abs=float(np.max(np.abs(error), initial=0.0)),
        rmse=float(norm / math.sqrt(max(1, len(error)))),
        relative_rmse=float(norm / max(1e-12, norm_lhs)),
        cosine=float(np.dot(lhs, rhs) / (norm_lhs * norm_rhs)) if norm_lhs * norm_rhs else None,
        compared=len(error),
    )
    return dict(metrics=metrics, limits=limits, passed=all(metrics[k] <= v for k, v in limits.items()))


def bool_mask(values, name):
    mask = np.asarray(values)
    if mask.dtype.kind != "b":
        raise ValueError(f"{name} must contain booleans")
    return mask


def prediction_comparison(encoded, expected, actual, limits, observed_limits=WAN_GATE, official=True):
    observed = bool_mask(encoded["observed"], "observed")
    mask = bool_mask(encoded["action_valid"], "action_valid")
    video_shape = np.asarray(encoded["video"]).shape
    if len(video_shape) != 2 or observed.shape != video_shape[:1] or mask.ndim != 2:
        raise ValueError("Unexpected encoded fixture mask or matrix shape")
    reference_video = finite_matrix(expected["video"], video_shape, "expected video")
    actual_video = finite_matrix(actual["video"], video_shape, "actual video")
    reference_action = finite_matrix(expected["action"], mask.shape, "expected action")
    actual_action = finite_matrix(actual["action"], mask.shape, "actual action")
    checks = dict(
        observed_video=difference(reference_video[observed], actual_video[observed], observed_limits),
        generated_video=difference(reference_video[~observed], actual_video[~observed], limits),
        action=difference(reference_action[mask], actual_action[mask], limits),
    )
    report = dict(**checks, action_padding_exact=bool(
        np.all(reference_action[~mask] == 0) and np.all(actual_action[~mask] == 0)))
    if official:
        source = finite_matrix(encoded["video"], video_shape, "encoded video")
        report["official_observed_exact"] = bool(np.array_equal(reference_video[observed], source[observed]))
    report["passed"] = (all(item["passed"] for item in checks.values()) and report["action_padding_exact"]
                        and report.get("official_observed_exact", True))
    return report


def check_metadata(expected, actual, token_ids, prediction):
    fields = {name: name in actual and json.dumps(actual[name]) == json.dumps(expected[name])
              for name in METADATA}
    actual_ids = actual.get("text_token_ids")
    valid_ids = (isinstance(actual_ids, list) and len(actual_ids) == len(expected["text_valid"])
                 and all(type(token) is int and 0 <= token < 2**32 for token in actual_ids))
    fields["text_token_ids"] = (None if token_ids is None else
                                valid_ids and actual_ids == token_ids)
    observed = bool_mask(expected["observed"], "observed")
    shape = np.asarray(expected["video"]).shape
    output = finite_matrix(prediction["video"], shape, "actual video")[observed]
    native_observed = finite_matrix(actual["observed_video"], output.shape, "metadata observed_video")
    preserved = bool(np.array_equal(native_observed, output))
    return dict(fields_exact=fields, token_ids_valid=valid_ids, observed_video_preserved_exact=preserved,
                passed=valid_ids and preserved and all(ok is not False for ok in fields.values()))


def decoded_comparison(expected, actual):
    lhs = finite_matrix(expected["decoded_action"], (24, 25), "official decoded_action")
    rhs = finite_matrix(actual["decoded_action"], (24, 25), "native decoded_action")
    valid_lhs = bool_mask(expected["decoded_valid"], "official decoded_valid")
    valid_rhs = bool_mask(actual["decoded_valid"], "native decoded_valid")
    result = difference(lhs, rhs, DECODER_GATE)
    result["validity_exact"] = bool(valid_lhs.shape == (24, 25) and valid_lhs.all()
                                    and np.array_equal(valid_lhs, valid_rhs))
    result["passed"] &= result["validity_exact"]
    return result


def preview_pixels(encoded, prediction, enabled):
    if not enabled:
        if "decoded_video" in prediction:
            raise ValueError("Unexpected decoded video when preview is disabled")
        return None
    from PIL import Image

    views = prediction["decoded_video"]
    if [view["source"] for view in views] != list(CAMERAS):
        raise ValueError("Decoded video camera order differs from the released profile")
    positions = np.array(encoded["video_positions"])
    ids = np.array(encoded["view_ids"])
    pixels = []
    for i, view in enumerate(views):
        time_count, height, width = 1 + positions[ids == i].max(axis=0)
        size = (int(width) * 16, int(height) * 16)
        count = 1 + (int(time_count) - 1) * 4
        if (view["width"], view["height"]) != size or len(view["frames"]) != count:
            raise ValueError(f"Decoded {CAMERAS[i]} has wrong frame dimensions or count")
        for payload in view["frames"]:
            png = base64.b64decode(payload, validate=True)
            with Image.open(io.BytesIO(png)) as image:
                if (image.format, image.mode, image.size) != ("PNG", "RGB", size):
                    raise ValueError(f"Decoded {CAMERAS[i]} must contain RGB PNG frames of size {size}")
                pixels.append(np.asarray(image).ravel())
    return np.concatenate(pixels)


def compare_previews(args, encoded, results, report):
    """Decode each distinct native latent with the pinned CPU VAE after both runtime processes exit."""
    import torch
    if __package__:
        from .video_reference import decode_view, load_encoder
    else:
        from video_reference import decode_view, load_encoder

    vae = (args.components.parent / read(args.components)["wan_vae"]).resolve()
    encoder = load_encoder(args.official, vae, args.threads)
    ids = np.asarray(encoded["view_ids"])
    positions = np.asarray(encoded["video_positions"])
    cache = {}
    for side, (prediction, pixels) in results.items():
        if pixels is None:
            continue
        latent = finite_matrix(prediction["video"], (len(ids), 48), "video")
        digest = hashlib.sha256(latent.tobytes()).hexdigest()
        if digest not in cache:
            frames = []
            for i in range(len(CAMERAS)):
                shape = tuple(map(int, 1 + positions[ids == i].max(axis=0)))
                rows = torch.from_numpy(latent[ids == i])
                frames.extend(np.asarray(image).ravel() for image in decode_view(encoder, rows, shape))
            cache[digest] = np.concatenate(frames)
        result = difference(cache[digest], pixels, PNG_GATE)
        result["latent_f32_sha256"] = digest
        report[side]["decoded_video"]["official_vae"] = result
        report[side]["decoded_video"]["passed"] &= result["passed"]
        report[side]["passed"] &= result["passed"]


def admission_cases(payload):
    observation = payload["observation"]
    cameras = {**observation["cameras"], "head_camera": "!"}
    reflected = [[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    return [
        ("malformed_state", {**payload, "observation": {**observation, "state": []}}, 400, "observation.state"),
        ("unknown_stream", {**payload, "stream": True}, 400, "unknown field `stream`"),
        ("mixed_input", {**payload, "video": []}, 400, "cannot combine"),
        ("invalid_camera", {**payload, "observation": {**observation, "cameras": cameras}}, 400, "base64 PNG or JPEG"),
        ("invalid_pose", {**payload, "observation": {**observation, "camera_extrinsic": reflected}}, 400, "finite rigid"),
        ("invalid_noise", {**payload, "action_noise": []}, 400, "Noise row counts"),
    ]


def server_checks(port, payload, timeout):
    cases = [(name, WORLD_ACTION, body, status, reason) for name, body, status, reason in admission_cases(payload)]
    cases.extend((route, route, {}, 404, "") for route in UNRELATED)
    checks = {}
    for label, route, case, expected, reason in cases:
        status, _, body = http_request(port, route, timeout, json.dumps(case, separators=(",", ":")).encode("utf-8"))
        message = body[:512].decode(errors="replace")
        checks[label] = dict(status=status, expected=expected, body=message,
                             passed=status == expected and reason in message)
        if reason:
            checks[label]["expected_message"] = reason
    return checks


def run_server(args, command, env, info, request, output, log):
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    command.extend(["--host", HOST, "--port", str(port)])
    info["url"] = f"http://{HOST}:{port}{WORLD_ACTION}"
    start = time.perf_counter()
    with log.open("wb") as handle, subprocess.Popen(
        command, env=env, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
    ) as process:
        try:
            wait_for_server(process, port, log, start + args.timeout)
            info["startup_seconds"] = time.perf_counter() - start
            info["checks"] = server_checks(port, request, args.timeout)
            failed = [name for name, result in info["checks"].items() if not result["passed"]]
            if failed:
                raise ValueError(f"Native HTTP admission checks failed for {', '.join(failed)}")
            start = time.perf_counter()
            try:
                status, content_type, result = http_request(port, WORLD_ACTION, args.timeout, args.request.read_bytes())
            finally:
                info["seconds"] = time.perf_counter() - start
            info.update(status=status, content_type=content_type)
            output.write_bytes(result)
            if (status, content_type) != (200, "application/json"):
                raise ValueError(f"Expected native HTTP 200 JSON, got {status} {content_type}")
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def validate_reuse(directory, request_sha256):
    if sha256(directory / "request.json") != request_sha256:
        raise ValueError("Saved request SHA256 differs from the generated request")
    return True


CHECK_ERRORS = (KeyError, OSError, ValueError, TypeError, OverflowError, ImportError, RuntimeError,
                subprocess.SubprocessError, http.client.HTTPException)


def grade(function, *args):
    try:
        return function(*args)
    except CHECK_ERRORS as error:
        return dict(passed=False, error=str(error))


def trace_report(log, policy):
    trace = compute_trace(log, policy)
    if policy == "cpu" and trace["backend"] != "Cpu":
        raise ValueError("CPU request used Vulkan for the world-action sampler")
    contents = log.read_text(encoding="utf-8", errors="replace")
    for component in ("text", "da3"):
        counters = re.findall(
            rf"^motubrain2\.{component} (?:reference_view=\d+ )?device_linears=(\d+) device_attention=(\d+)$",
            contents, re.MULTILINE,
        )
        if len(counters) != 1:
            raise ValueError(f"Expected a single {component} counter pair")
        linears, attention = map(int, counters[0])
        if policy == "cpu" and (linears or attention):
            raise ValueError(f"CPU request used Vulkan for {component}")
        trace[component] = dict(device_linears=linears, device_attention=attention)
    return dict(**trace, passed=True)


def metadata_report(encoded, metadata, token_ids, actual):
    if not metadata.is_file():
        raise ValueError("Native metadata dump missing. Build with --features parity-trace.")
    return check_metadata(encoded, read(metadata), token_ids, actual)


def decode_with_oracle(args, bundle, output, oracle_decoded, actual):
    oracle_decoded.unlink(missing_ok=True)
    bridge_command = [sys.executable, str(Path(__file__).with_name("observation.py")),
                      "decode", str(args.observation), str(output), str(oracle_decoded),
                      "--official", str(args.official), "--bundle", str(bundle)]
    subprocess.run(bridge_command, check=True, timeout=args.timeout)
    return decoded_comparison(read(oracle_decoded), actual)


def exercise(args, side, request, encoded, reference, token_ids, bundle, report):
    source = args.reuse_dir or args.output
    output = source / f"{side}.json"
    log = source / ("cli.log" if side == "cli" else "server.log")
    metadata = source / f"{side}-metadata.json"
    info = report[side] = dict(source="reused" if args.reuse_dir else "ran", output=str(output),
                               log=str(log), metadata_path=str(metadata), passed=False)
    try:
        if args.reuse_dir is None:
            for path in (output, metadata):
                path.unlink(missing_ok=True)
            env = {**os.environ, "RMI_COMPUTE_TRACE": "1", METADATA_ENV: str(metadata)}
            binary = args.cli_bin if side == "cli" else args.server_bin
            command = [str(binary), "--model", str(args.model), "--world-action-components", str(args.components),
                       "--threads", str(args.threads), "--compute", args.compute]
            info["command"] = command
            if side == "cli":
                args.cli_output, args.cli_log = output, log
                command.extend(["--world-action-request", str(args.request)])
                run_cli(args, command, env, info)
            else:
                run_server(args, command, env, info, request, output, log)
        actual = read(output)
    except CHECK_ERRORS as error:
        info["error"] = str(error)
        return None, None
    info["execution_trace"] = grade(trace_report, log, args.compute)
    for key in ("backend", "device_linears", "device_attention"):
        info[key] = info["execution_trace"].get(key)
    info["normalized"] = grade(prediction_comparison, encoded, reference, actual, GATES[args.gate])
    info["metadata"] = grade(metadata_report, encoded, metadata, token_ids, actual)
    oracle_decoded = args.output / f"{side}-bridge-decoded.json"
    info["decoded_action"] = grade(decode_with_oracle, args, bundle, output, oracle_decoded, actual)
    try:
        pixels = preview_pixels(encoded, actual, args.decode_video)
        info["decoded_video"] = dict(requested=args.decode_video, passed=True,
                                     rgb_values=0 if pixels is None else pixels.size)
    except CHECK_ERRORS as error:
        pixels = None
        info["decoded_video"] = dict(requested=args.decode_video, passed=False, error=str(error))
    info["passed"] = all(info[name]["passed"] for name in (
        "execution_trace", "normalized", "metadata", "decoded_action", "decoded_video",
    ))
    return actual, pixels


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    generate = commands.add_parser("input", help="write native request JSON from a local fixture")
    smoke = commands.add_parser("smoke", help="test both native transports against the same-file reference")
    for name in ("model", "components"):
        smoke.add_argument(name, type=Path)
    for command in (generate, smoke):
        command.add_argument("observation", type=Path, help="synthetic observation with local image paths")
        command.add_argument("encoded", type=Path, help="matching offline encoded request with explicit noise")
        if command == smoke:
            command.add_argument("reference", type=Path, help="same-file Python prediction for the encoded request")
        command.add_argument("output", type=Path, help="request JSON path" if command == generate else "artifact directory")
        command.add_argument("--steps", type=int, help="preserve the fixture's step count or its use of the model default")
        command.add_argument("--decode-video", action="store_true", help="request and validate PNG previews")
    smoke.add_argument("--gate", choices=GATES, required=True)
    smoke.add_argument("--official", type=Path, required=True, help="clean checkout at the pinned oracle commit")
    smoke.add_argument("--token-ids", type=Path, help="optional reference tokenizer IDs JSON array")
    smoke.add_argument("--compute", choices=("cpu", "auto"), default="cpu")
    smoke.add_argument("--threads", type=int, default=4)
    smoke.add_argument("--timeout", type=float, default=3600)
    smoke.add_argument("--cli-bin", type=Path, default=BIN_DIR / "rust-model-inference")
    smoke.add_argument("--server-bin", type=Path, default=BIN_DIR / "rust-model-server")
    smoke.add_argument("--skip-cli", action="store_true")
    smoke.add_argument("--skip-http", action="store_true")
    smoke.add_argument("--reuse-dir", type=Path, help="grade a saved run with a matching request SHA256")
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    return parser, args


def main():
    parser, args = options()
    try:
        record = read(args.observation)
        fields = CONTROLS if args.mode == "input" else CONTROLS | set(METADATA) | {"video"}
        encoded = read_encoded(args.encoded, fields)
        request = make_request(record, args.observation.parent, encoded, args.steps, args.decode_video)
        if args.mode == "input":
            if args.output in {args.observation, args.encoded}:
                raise ValueError("Output must differ from the fixture inputs")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write(args.output, request)
            return 0
        steps = request.get("steps", SAMPLING["steps"])
        if steps != encoded.get("steps", SAMPLING["steps"]):
            raise ValueError("Smoke steps must match the offline request used to make the reference")
        if args.skip_cli and args.skip_http:
            raise ValueError("Choose at least one native transport")
        if not 1 <= args.threads <= 256 or not math.isfinite(args.timeout) or args.timeout <= 0:
            raise ValueError("Expected 1 to 256 threads and a positive finite timeout")
        if args.output == args.reuse_dir:
            raise ValueError("Use a separate output directory when grading saved artifacts")
        args.request = args.output / "request.json"
        artifacts = [args.request, args.output / "report.json", args.output / "transports.json"]
        for side, log in (("cli", "cli.log"), ("http", "server.log")):
            artifacts.append(args.output / f"{side}-bridge-decoded.json")
            if args.reuse_dir is None:
                artifacts += [args.output / f"{side}.json", args.output / f"{side}-metadata.json", args.output / log]
        bundle = (args.components.parent / read(args.components)["bundle"]).resolve()
        inputs = {value for value in vars(args).values() if isinstance(value, Path)} - {args.request}
        if args.reuse_dir:
            inputs.update(path.resolve() for path in args.reuse_dir.iterdir())
        if any(path.resolve() in inputs for path in artifacts):
            raise ValueError("An artifact path would overwrite a fixture input")
        reference = read(args.reference)
        if not prediction_comparison(encoded, reference, reference, GATES[args.gate])["passed"]:
            raise ValueError("Reference violates the source fixture's output constraints")
        token_ids = read(args.token_ids) if args.token_ids else None
        if args.token_ids and (not isinstance(token_ids, list) or len(token_ids) != len(encoded["text_valid"])
                               or any(type(token) is not int or not 0 <= token < 2**32 for token in token_ids)):
            raise ValueError("Reference tokenizer IDs must be a JSON array of unsigned 32-bit integers matching text_valid")
        args.output.mkdir(parents=True, exist_ok=True)
        write(args.request, request)
        report = dict(model=str(args.model), components=str(args.components), gate=args.gate, compute=args.compute,
                      threads=args.threads, steps=steps, request_sha256=sha256(args.request),
                      encoded_sha256=sha256(args.encoded), reference_sha256=sha256(args.reference))
        if args.reuse_dir is not None:
            validate_reuse(args.reuse_dir, report["request_sha256"])
            report["reuse_dir"] = str(args.reuse_dir)
    except CHECK_ERRORS as error:
        parser.error(str(error))

    sides = [side for side in ("cli", "http") if not getattr(args, f"skip_{side}")]
    results = {}
    transports = {"request_sha256": report["request_sha256"], "compute": args.compute}
    for side in sides:
        results[side] = exercise(args, side, request, encoded, reference, token_ids, bundle, report)
        # Preserve the transport evidence even if a later process (e.g. the
        # full-size CPU VAE) is interrupted. Only report.json grades the run.
        transports[side] = {k: v for k, v in report[side].items() if k in (
            "command", "source", "seconds", "startup_seconds", "status", "content_type",
            "checks", "execution_trace", "output", "metadata_path", "log", "error",
        )}
        write(args.output / "transports.json", transports)
    if args.decode_video and any(pixels is not None for _, pixels in results.values()):
        try:
            compare_previews(args, encoded, results, report)
        except CHECK_ERRORS as error:
            for side, (_, pixels) in results.items():
                if pixels is not None:
                    report[side]["decoded_video"].update(passed=False, error=str(error))
                    report[side]["passed"] = False
    passed = all(report[side]["passed"] for side in sides)
    if len(results) == 2 and all(prediction is not None for prediction, _ in results.values()):
        cli, cli_preview = results["cli"]
        http, http_preview = results["http"]
        transport = grade(prediction_comparison, encoded, cli, http, TRANSPORT_GATE, TRANSPORT_GATE, False)
        report["cli_vs_http"] = transport
        passed &= transport["passed"]
        if cli_preview is not None and http_preview is not None:
            report["cli_vs_http_video"] = grade(difference, cli_preview, http_preview, PNG_GATE)
            passed &= report["cli_vs_http_video"]["passed"]
    report["passed"] = passed
    text = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "report.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
