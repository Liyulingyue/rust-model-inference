"""Opt-in hardware tests use the existing tiny WAM and both public binaries."""
import copy
import json
import os
import re
import shutil
import socket
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from tools.oracle.motubrain2 import smoke


FIXTURE = Path(__file__).resolve().parents[3] / "target/motubrain2-contract"
MODEL = FIXTURE / "tiny/q4_0.gguf"
CLI = smoke.BIN_DIR / "rust-model-inference"
SERVER = smoke.BIN_DIR / "rust-model-server"
hardware = pytest.mark.skipif(
    os.getenv("RMI_MOTUBRAIN_TEST_VULKAN") != "1",
    reason="set RMI_MOTUBRAIN_TEST_VULKAN=1 with a hardware Vulkan ICD and the tiny fixture",
)


def test_layer_fixture_remaps_features_and_retains_final_block():
    from tools.oracle.motubrain2.compare import layer_fixture

    config = dict(depth=24, bridge_start=6, bridge_end=24, feature_layers=[9, 11, 23], feature_dim=1024)
    request = dict(features=[["nine"], ["eleven"], ["last"]], features_valid=[True])
    sliced, sample = layer_fixture(config, request, [0, 6, 11, 23])
    assert sliced == dict(depth=4, bridge_start=1, bridge_end=4, feature_layers=[2, 3], feature_dim=1024)
    assert sample == dict(features=[["eleven"], ["last"]], features_valid=[True])
    assert config["depth"] == 24 and len(request["features"]) == 3
    for invalid in ([], [0, 9], [0, 23, 23], [-1, 23], [11, 6, 23]):
        with pytest.raises(ValueError):
            layer_fixture(config, request, invalid)


def test_graph_trace_distinguishes_submissions_from_uploads(tmp_path):
    log = tmp_path / "graph.log"
    log.write_text(
        "motubrain2 graph available_bytes=9000 cache_budget=8500 full=true tile=128\n"
        "motubrain2 graph step=1 submissions=5 cache_hits=0 uploads=55 streamed=0 resident_bytes=777\n"
        "motubrain2 graph step=2 submissions=10 cache_hits=23 uploads=55 streamed=0 resident_bytes=777\n"
        "compute requested=Vulkan scope=motubrain2.sample backend=Vulkan rows=8\n"
        "compute counters=device_cumulative ComputeStats { submissions: 11, static_uploads: 56 }\n"
        "motubrain2 device_linears=78 device_attention=12\n"
    )
    info = smoke.compute_trace(log, "vulkan")
    assert info["graph"]["plan"]["full"] is True
    assert info["graph"]["steps"][-1]["uploads"] == 55
    assert info["graph"]["steps"][-1]["submissions"] == 10
    assert info["device_cumulative"]["submissions"] == 11


@hardware
@pytest.mark.parametrize("limit", [None, 1, 0], ids=["resident", "mixed", "streaming"])
def test_residency_and_sampling_budget(tmp_path, limit):
    env = {**os.environ, "RMI_COMPUTE_TRACE": "1"}
    env.pop("RMI_MOTUBRAIN_CACHE_MIB", None)
    if limit is not None:
        env["RMI_MOTUBRAIN_CACHE_MIB"] = str(limit)
    request = FIXTURE / "tiny-request.json"
    log = tmp_path / "cli.log"
    with log.open("wb") as stderr:
        raw = subprocess.check_output([
            CLI, "--model", MODEL, "--compute", "vulkan", "--threads", "2",
            "--world-action-request", request,
        ], stderr=stderr, env=env, timeout=90)
    result = json.loads(raw)
    ref = smoke.read(FIXTURE / "tiny-ref-q4_0.json")
    # This deliberately uses the stricter tiny-graph F32 implementation gate
    # against an independently dequantized copy of the same Q4_0 weights.
    assert smoke.comparison(smoke.read(request), ref, result, smoke.GATES["f32"])["passed"]
    info = smoke.compute_trace(log, "vulkan")
    assert info["backend"] == "Vulkan"
    plan = info["graph"]["plan"]
    steps = info["graph"]["steps"]
    assert len(steps) == 3
    first, last = steps[0], steps[-1]
    assert last["submissions"] <= 3 * (3 + 2)
    assert last["resident_bytes"] <= plan["cache_budget"]
    # Only the final state crosses the host boundary during sampling. The
    # device startup self-test has a separate small readback.
    payload = 4 * sum(len(row) for rows in result.values() for row in rows)
    assert info["device_cumulative"]["host_read_bytes"] < 2 * payload
    if limit is None:
        assert plan["full"] and last["cache_hits"] > 0
        assert last["uploads"] == first["uploads"]
        assert last["streamed"] == 0
    else:
        assert not plan["full"] and last["streamed"] > 0
        assert last["uploads"] > first["uploads"]
        assert (last["cache_hits"] > 0) == (limit > 0)
        assert last["resident_bytes"] <= limit * 1024**2


@hardware
def test_warm_http_reuses_only_immutable_weights(tmp_path):
    """Change conditioning without changing the shape, then resize twice."""
    base = smoke.read(FIXTURE / "tiny-request.json")
    changed = copy.deepcopy(base)
    for row in changed["text"]:
        row[:] = [-x for x in row]
    changed["view_ids"] = [(i + 1) % 3 for i in changed["view_ids"]]
    for layer in changed["features"]:
        for row in layer:
            row[:] = [-x for x in row]
    changed["video_positions"] = [[t + 1, y + 3, x] for t, y, x in changed["video_positions"]]
    empty = copy.deepcopy(base)
    empty["text_valid"] = [False] * len(empty["text_valid"])
    empty["features_valid"] = [False] * len(empty["features_valid"])
    empty["steps"] = 1
    null = copy.deepcopy(base)
    null.update(text=[], text_valid=[])
    requests = [base, changed, empty, null, base]
    env = {**os.environ, "RMI_COMPUTE_TRACE": "1"}
    env.pop("RMI_MOTUBRAIN_CACHE_MIB", None)
    with socket.socket() as sock:
        sock.bind((smoke.HOST, 0))
        port = sock.getsockname()[1]
    log = tmp_path / "server.log"
    with log.open("wb") as stderr, subprocess.Popen([
        SERVER, "--model", MODEL, "--compute", "vulkan", "--threads", "2",
        "--host", smoke.HOST, "--port", str(port),
    ], stdout=stderr, stderr=subprocess.STDOUT, env=env) as process:
        try:
            smoke.wait_for_server(process, port, log, time.perf_counter() + 90)
            for request in requests:
                payload = json.dumps(request).encode()
                cpu = subprocess.check_output([
                    CLI, "--model", MODEL, "--compute", "cpu", "--threads", "2",
                    "--world-action-request", "-",
                ], input=payload, timeout=30)
                status, _, raw = smoke.http_request(port, smoke.WORLD_ACTION, 60, payload)
                assert status == 200, raw
                assert smoke.comparison(
                    request, json.loads(cpu), json.loads(raw), smoke.GATES["f32"]
                )["passed"]
        finally:
            process.terminate()
    trace = log.read_text()
    first_steps = re.findall(r"^motubrain2 graph step=1 .*? uploads=(\d+) ", trace, re.M)
    assert len(first_steps) == len(requests)
    assert int(first_steps[0]) > 0 and int(first_steps[1]) == 0
    assert trace.count("scope=motubrain2.sample backend=Vulkan") == len(requests)


@hardware
def test_trace_keeps_each_layer_and_sampling_step(tmp_path):
    request = FIXTURE / "tiny-request.json"
    streams = ("motubrain2.block.video", "motubrain2.block.action", "motubrain2.block.text",
               "motubrain2.sample.video", "motubrain2.sample.action")

    def checkpoints(policy):
        path = tmp_path / f"{policy}.jsonl"
        env = {**os.environ, "RMI_PARITY_TRACE": str(path),
               "RMI_PARITY_FILTER": ",".join(streams)}
        subprocess.check_output([
            CLI, "--model", MODEL, "--compute", policy, "--threads", "2",
            "--world-action-request", request,
        ], env=env, timeout=90)
        entries = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(entries) == 3 * (3 * 3 + 2)
        tensors = {}
        for row in entries:
            key = (row["name"], row["occurrence"], row["layer"])
            assert key not in tensors and row["finite"]
            tensors[key] = np.fromfile(row["binary_path"], dtype="<f4").reshape(row["shape"])
        return tensors

    cpu, gpu = checkpoints("cpu"), checkpoints("vulkan")
    assert cpu.keys() == gpu.keys()
    for key, expected in cpu.items():
        np.testing.assert_allclose(gpu[key], expected, rtol=5e-4, atol=3e-3, err_msg=str(key))


@hardware
def test_uniform_euler_with_native_bf16(tmp_path):
    for filename in ("config.json", "model.safetensors"):
        shutil.copyfile(FIXTURE / "tiny" / filename, tmp_path / filename)
    schedule = smoke.read(FIXTURE / "tiny" / "sampling.json")
    schedule.update(video_shift=1.0, action_shift=1.0)
    (tmp_path / "sampling.json").write_text(json.dumps(schedule))
    request = FIXTURE / "tiny-request.json"

    def sample(policy):
        return json.loads(subprocess.check_output([
            CLI, "--model", tmp_path, "--compute", policy, "--threads", "2",
            "--world-action-request", request,
        ], timeout=90))

    assert smoke.comparison(
        smoke.read(request), sample("cpu"), sample("vulkan"), smoke.GATES["bf16"]
    )["passed"]
