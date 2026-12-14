"""Exercise Motubrain world/action CLI and HTTP and save the responses and compute traces."""

import argparse
import hashlib
import http.client
import json
import math
import os
import re
import socket
import subprocess
import time
from pathlib import Path

import numpy as np

if __package__:
    from .compare import GATES, metrics, read
else:
    from compare import GATES, metrics, read


BIN_DIR = Path(__file__).resolve().parents[3] / "target/release-fast"
HOST = "127.0.0.1"
WORLD_ACTION = "/v1/world/actions"
UNRELATED = (
    "/v1/chat/completions",
    "/v1/images/generations",
    "/v1/videos/generations",
)
TRANSPORT_GATE = {"relative_rmse": 1e-4, "max_abs": 1e-4}


def compute_trace(path, policy):
    log = path.read_text(encoding="utf-8", errors="replace")
    samples = re.findall(
        r"^compute requested=(Cpu|Auto|Vulkan) scope=motubrain2\.sample "
        r"backend=(Cpu|Vulkan) rows=\d+$", log, re.MULTILINE,
    )
    counters = re.findall(
        r"^motubrain2 device_linears=(\d+) device_attention=(\d+)$", log, re.MULTILINE,
    )
    if len(samples) != 1 or len(counters) != 1:
        raise ValueError(f"Expected one Motubrain sample trace and counter pair in {path}")
    requested, backend = samples[0]
    linears, attention = map(int, counters[0])
    if requested.lower() != policy:
        raise ValueError(f"Compute trace requested {requested}, expected {policy} in {path}")
    if (backend == "Vulkan") != (linears + attention > 0):
        raise ValueError(f"Backend and device counters disagree in {path}")
    info = dict(backend=backend, device_linears=linears, device_attention=attention)
    # Counters are cumulative over this fresh CLI/server process. Keep
    # transfer submissions separate from mapped-memory traffic on UMA.
    stats = re.findall(r"^compute counters=device_cumulative ComputeStats \{ ([^}]+) \}", log, re.MULTILINE)
    if stats:
        info["device_cumulative"] = {
            name: int(value) for name, value in re.findall(r"(\w+): (\d+)", stats[-1])
        }
    graph = re.findall(r"^motubrain2 graph (.*)$", log, re.MULTILINE)
    if graph and backend == "Vulkan":
        def fields(row):
            return {
                key: int(value) if value.isdigit() else value == "true"
                for key, value in re.findall(r"(\w+)=(\d+|true|false)\b", row)
            }

        plans = [fields(row) for row in graph if row.startswith("available_bytes=")]
        steps = [fields(row) for row in graph if row.startswith("step=")]
        if steps:
            info["graph"] = {"plan": plans[-1] if plans else None, "steps": steps}
    return info


def validate_prediction(request, result):
    if not isinstance(result, dict) or result.keys() != {"video", "action"}:
        raise ValueError("Prediction must contain video and action arrays")
    for name, input_key in (("video", "video"), ("action", "action_valid")):
        shape = np.asarray(request[input_key]).shape
        values = np.asarray(result[name], dtype=object)
        if values.ndim != 2 or values.shape != shape:
            raise ValueError(f"{name}: output shape {values.shape} must be {shape}")
        message = f"{name}: output values must be finite numbers"
        if any(type(value) not in (int, float) for value in values.flat):
            raise ValueError(message)
        try:
            # A shortest round-trip JSON number can round down to f32::MAX.
            with np.errstate(over="ignore"):
                finite = np.isfinite(values.astype(np.float32)).all()
        except OverflowError as error:
            raise ValueError(message) from error
        if not finite:
            raise ValueError(message)
    for name, measure in metrics(request, result, result).items():
        if not measure["constraints_exact"]:
            raise ValueError(f"{name}: output changed an observed token or invalid action value")


def comparison(request, expected, actual, limits):
    measure = metrics(request, expected, actual)
    passed = all(
        row["constraints_exact"] and all(row[key] <= limit for key, limit in limits.items())
        for row in measure.values()
    )
    return dict(metrics=measure, limits=limits or None, passed=passed)


def run_cli(args, command, env, info):
    with args.cli_output.open("wb") as stdout, args.cli_log.open("wb") as stderr:
        started = time.perf_counter()
        try:
            run = subprocess.run(
                command, env=env, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                timeout=args.timeout,
            )
        finally:
            info["seconds"] = time.perf_counter() - started
    info["exit_code"] = run.returncode
    if run.returncode != 0:
        raise ValueError(f"CLI exited with status {run.returncode}. See {args.cli_log}")


def http_request(port, path, timeout, body=None):
    connection = http.client.HTTPConnection(HOST, port, timeout=timeout)
    try:
        if body is None:
            connection.request("GET", path)
        else:
            connection.request("POST", path, body=body, headers={"Content-Type": "application/json"})
        with connection.getresponse() as response:
            return response.status, response.headers.get_content_type(), response.read()
    finally:
        connection.close()


def wait_for_server(process, port, path, deadline):
    marker = f"Server listening on http://{HOST}:{port}".encode()
    with path.open("rb") as log:
        pending = b""
        while time.perf_counter() < deadline:
            if (code := process.poll()) is not None:
                raise ValueError(f"Server exited with status {code}. See {path}")
            lines = (pending + log.read()).split(b"\n")
            pending = lines.pop()
            if marker in lines:
                timeout = max(0.001, min(2, deadline - time.perf_counter()))
                status, _, body = http_request(port, "/health", timeout)
                if status == 200 and body == b"ok":
                    return
                raise ValueError(f"Unexpected /health response with HTTP {status}. See {path}")
            time.sleep(0.05)
    raise ValueError(f"Timed out waiting for the server. See {path}")


def check_error_routes(request, port, timeout):
    checks = {}
    malformed = (
        ("video_shape", "video", [[]] + request["video"][1:]),
        ("action_valid_shape", "action_valid", [[]] + request["action_valid"][1:]),
        ("unknown_stream", "stream", True),
    )
    for name, field, value in malformed:
        payload = json.dumps({**request, field: value}, separators=(",", ":")).encode()
        status, _, body = http_request(port, WORLD_ACTION, timeout, payload)
        checks[name] = dict(status=status, expected=400, body=body[:1024].decode(errors="replace"))
    for path in UNRELATED:
        status, _, _ = http_request(port, path, timeout, b"{}")
        checks[path] = dict(status=status, expected=404)
    return checks


def run_http(args, command, env, info, request, payload):
    args.http_output.unlink(missing_ok=True)
    with socket.socket() as reservation:
        reservation.bind((HOST, 0))
        port = reservation.getsockname()[1]
    command = [*command, "--host", HOST, "--port", str(port)]
    info["command"] = command
    info["url"] = f"http://{HOST}:{port}{WORLD_ACTION}"
    startup = time.perf_counter()
    with args.http_log.open("wb") as log, subprocess.Popen(
        command, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
    ) as process:
        try:
            wait_for_server(process, port, args.http_log, startup + args.timeout)
            info["startup_seconds"] = time.perf_counter() - startup
            started = time.perf_counter()
            try:
                status, content_type, body = http_request(port, WORLD_ACTION, args.timeout, payload)
            finally:
                info["seconds"] = time.perf_counter() - started
            info.update(status=status, content_type=content_type)
            args.http_output.write_bytes(body)
            if status != 200 or content_type != "application/json":
                raise ValueError(f"Expected HTTP 200 JSON. Got HTTP {status} {content_type}")
            info["checks"] = check_error_routes(request, port, args.timeout)
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def exercise(args, side, report, request, payload, env):
    if getattr(args, f"skip_{side}"):
        report[side] = {"source": "skipped"}
        return None
    output = getattr(args, f"{side}_output")
    log = getattr(args, f"{side}_log")
    reused = getattr(args, f"reuse_{side}")
    info = report[side] = dict(
        source="reused" if reused else "ran", output=str(output), log=str(log) if log else None,
        seconds=None, backend=None, device_linears=None, device_attention=None, passed=False,
    )
    try:
        if not reused:
            binary = args.cli_bin if side == "cli" else args.server_bin
            command = [str(binary), "--model", str(args.model), "--threads", str(args.threads),
                       "--compute", args.compute]
            if side == "cli":
                command += ["--world-action-request", str(args.request)]
                info["command"] = command
                run_cli(args, command, env, info)
            else:
                run_http(args, command, env, info, request, payload)
        if log is not None:
            info.update(compute_trace(log, args.compute))
            if args.compute == "cpu" and info["backend"] != "Cpu":
                raise ValueError(f"CPU policy used the device. See {log}")
            if args.compute == "vulkan" and not (info["device_linears"] and info["device_attention"]):
                raise ValueError(f"Strict Vulkan did not execute device projections and attention. See {log}")
        result = read(output)
        validate_prediction(request, result)
        failures = [name for name, check in info.get("checks", {}).items()
                    if check["status"] != check["expected"]]
        if failures:
            info["error"] = f"Unexpected HTTP statuses for {', '.join(failures)}"
        info["passed"] = not failures
        return result
    except (ValueError, TypeError, KeyError, OSError, subprocess.TimeoutExpired, http.client.HTTPException) as error:
        info["error"] = str(error)
        return None


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("request", type=Path, help="pre-encoded world/action request JSON")
    parser.add_argument("output_dir", type=Path, help="directory for the outputs, logs and report.json")
    parser.add_argument("--compute", choices=("cpu", "auto", "vulkan"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=1800, help="seconds per startup, CLI run or HTTP request")
    parser.add_argument("--cli-bin", type=Path, default=BIN_DIR / "rust-model-inference")
    parser.add_argument("--server-bin", type=Path, default=BIN_DIR / "rust-model-server")
    parser.add_argument("--reference", type=Path, help="optional official reference prediction JSON")
    parser.add_argument("--gate", choices=GATES, help="acceptance limits for comparisons to --reference")
    for name, default in TRANSPORT_GATE.items():
        parser.add_argument(f"--transport-{name.replace('_', '-')}", type=float, default=default,
                            help=f"CLI/HTTP {name} limit (default: {default:g})")
    for side in ("cli", "http"):
        choice = parser.add_mutually_exclusive_group()
        choice.add_argument(f"--skip-{side}", action="store_true", help=f"omit the {side.upper()} check")
        choice.add_argument(f"--{side}-output", type=Path, help=f"reuse an existing {side.upper()} prediction JSON")
        parser.add_argument(f"--{side}-log", type=Path,
                            help=f"compute trace log for the reused {side.upper()} prediction")
    args = parser.parse_args()
    if args.gate and not args.reference:
        parser.error("--gate requires --reference")
    if args.skip_cli and args.skip_http:
        parser.error("Cannot skip both CLI and HTTP")
    if not 1 <= args.threads <= 256:
        parser.error("--threads must be between 1 and 256")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    for name in TRANSPORT_GATE:
        value = getattr(args, f"transport_{name}")
        if not math.isfinite(value) or value < 0:
            parser.error(f"Transport {name} limit must be non-negative and finite")
    for name, path in vars(args).items():
        if isinstance(path, Path):
            setattr(args, name, path.resolve())
    inputs = {v for v in vars(args).values() if isinstance(v, Path)}
    artifacts = [args.output_dir / "report.json"]
    for side, log_name in (("cli", "cli.log"), ("http", "server.log")):
        output = getattr(args, f"{side}_output")
        log = getattr(args, f"{side}_log")
        setattr(args, f"reuse_{side}", output is not None)
        if log and output is None:
            parser.error(f"--{side}-log requires --{side}-output")
        if output is None and not getattr(args, f"skip_{side}"):
            output = args.output_dir / f"{side}.json"
            log = args.output_dir / log_name
            artifacts.extend((output, log))
            setattr(args, f"{side}_output", output)
            setattr(args, f"{side}_log", log)
    if any(path.resolve() in inputs for path in artifacts):
        parser.error("The output directory contains an artifact path that would overwrite an input")
    return parser, args


def main():
    parser, args = options()
    try:
        payload = args.request.read_bytes()
        request = json.loads(payload)
        if not isinstance(request, dict):
            raise ValueError("World/action request must be a JSON object")
        reference = read(args.reference) if args.reference else None
        if args.reference:
            validate_prediction(request, reference)
    except (ValueError, TypeError, KeyError, OSError) as error:
        parser.error(str(error))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = dict(model=str(args.model), request=str(args.request), threads=args.threads,
                  request_sha256=hashlib.sha256(payload).hexdigest(), compute=args.compute)
    env = {**os.environ, "RMI_COMPUTE_TRACE": "1"}
    predictions = {side: exercise(args, side, report, request, payload, env) for side in ("cli", "http")}
    passed = all(report[side].get("passed", report[side]["source"] == "skipped") for side in predictions)
    if all(result is not None for result in predictions.values()):
        limits = {name: getattr(args, f"transport_{name}") for name in TRANSPORT_GATE}
        par = comparison(request, predictions["cli"], predictions["http"], limits)
        report["cli_vs_http"] = par
        passed = passed and par["passed"]
    if args.reference:
        report["reference"] = str(args.reference)
        report["gate"] = args.gate
        comparisons = {side: comparison(request, reference, result, GATES[args.gate] if args.gate else {})
                       for side, result in predictions.items() if result is not None}
        report["reference_comparisons"] = comparisons
        passed = passed and all(item["passed"] for item in comparisons.values())
    report["passed"] = passed
    text = json.dumps(report, indent=2, allow_nan=False)
    (args.output_dir / "report.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
