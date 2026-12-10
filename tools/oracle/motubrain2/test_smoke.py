import json
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]
SMOKE = Path(__file__).with_name("smoke.py")
FIXTURE = ROOT / "target/motubrain2-contract"
MODEL = FIXTURE / "tiny/f32.gguf"
REQUEST = FIXTURE / "tiny-request.json"
REFERENCE = FIXTURE / "tiny-ref-f32.json"
BIN_DIR = ROOT / "target/release-fast"

pytestmark = pytest.mark.skipif(
    not all(path.is_file() for path in (MODEL, REQUEST, REFERENCE)),
    reason="requires the Motubrain tiny fixture in target/motubrain2-contract",
)


def smoke(output, *flags, model=MODEL):
    return subprocess.run(
        [sys.executable, SMOKE, model, REQUEST, output, "--compute", "cpu",
         "--threads", "2", "--timeout", "30", *flags],
        cwd=ROOT, capture_output=True, text=True, timeout=60,
    )


@pytest.mark.skipif(
    not all((ROOT / "target/release-fast" / name).is_file()
            for name in ("rust-model-inference", "rust-model-server")),
    reason="requires both release-fast binaries",
)
@pytest.mark.parametrize("storage", ("f32", "f16", "q4_0"))
def test_real_tiny_cli_and_http_report_compute_and_route_contract(tmp_path, storage):
    model = FIXTURE / "tiny" / f"{storage}.gguf"
    reference = FIXTURE / f"tiny-ref-{storage}.json"
    if not (model.is_file() and reference.is_file()):
        pytest.skip(f"requires the Motubrain {storage} fixture and reference")
    result = smoke(tmp_path, "--reference", reference, "--gate", "f32", model=model)
    assert result.returncode == 0, result.stderr or result.stdout
    report = json.loads((tmp_path / "report.json").read_text())
    for side in ("cli", "http"):
        assert report[side]["source"] == "ran"
        assert report[side]["seconds"] > 0
        assert report[side]["backend"] == "Cpu"
        assert report[side]["device_linears"] == report[side]["device_attention"] == 0
        comparison = report["reference_comparisons"][side]
        assert comparison["passed"]
        # The small graph can isolate accidental F16 or Q8 activation
        # rounding because the reference decodes the very same weights.
        assert max(stream["max_abs"] for stream in comparison["metrics"].values()) < 1e-5
    assert report["http"]["startup_seconds"] > 0
    assert report["http"]["status"] == 200
    checks = report["http"]["checks"]
    assert checks["video_shape"]["status"] == 400
    assert checks["action_valid_shape"]["status"] == 400
    assert checks["unknown_stream"]["status"] == 400
    assert checks["/v1/chat/completions"]["status"] == 404
    assert checks["/v1/videos/generations"]["status"] == 404
    assert report["cli_vs_http"]["passed"]
    assert (tmp_path / "cli.json").is_file()
    assert (tmp_path / "http.json").is_file()


@pytest.mark.parametrize("serving", (False, True), ids=("cli", "server"))
@pytest.mark.parametrize("value", ([], ["bad"], ["--image-upscale"]), ids=("missing", "invalid", "flag"))
def test_world_action_rejects_invalid_thread_argument(serving, value):
    binary = BIN_DIR / ("rust-model-server" if serving else "rust-model-inference")
    if not binary.is_file():
        pytest.skip(f"requires {binary.name}")
    command = [binary, "--model", MODEL]
    if serving:
        command += ["--host", "127.0.0.1", "--port", "0"]
    else:
        command += ["--world-action-request", REQUEST]
    with subprocess.Popen(
        [*command, "--threads", *value], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=2)
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()
    assert process.returncode != 0
    assert b"--threads" in stderr, stderr.decode()
    assert not stdout


@pytest.mark.parametrize(("delta", "exit_code"), [(1e-6, 0), (0.2, 1)])
def test_reused_outputs_pass_only_within_transport_tolerance(tmp_path, delta, exit_code):
    modified = json.loads(REFERENCE.read_text())
    modified["video"][3][0] += delta  # First unobserved video row.
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps(modified))
    result = smoke(tmp_path, "--cli-output", REFERENCE, "--http-output", changed)
    assert result.returncode == exit_code, result.stderr or result.stdout
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["cli"]["source"] == report["http"]["source"] == "reused"
    assert report["http"]["backend"] is None
    comparison = report["cli_vs_http"]
    assert comparison["passed"] is (exit_code == 0)
    assert comparison["metrics"]["video"]["max_abs"] == pytest.approx(delta)


def test_skip_and_apply_reference_gate_to_remaining_output(tmp_path):
    modified = json.loads(REFERENCE.read_text())
    modified["video"][3][0] += 0.01
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps(modified))
    result = smoke(tmp_path, "--skip-cli", "--http-output", changed,
                   "--reference", REFERENCE, "--gate", "f32")
    assert result.returncode == 1, result.stderr or result.stdout
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["cli"]["source"] == "skipped"
    assert "cli_vs_http" not in report
    assert report["reference_comparisons"]["http"]["metrics"]["video"]["max_abs"] == pytest.approx(0.01)
    assert not report["reference_comparisons"]["http"]["passed"]


def test_reused_output_shape_must_match_request(tmp_path):
    modified = json.loads(REFERENCE.read_text())
    modified["video"][0].pop()
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps(modified))
    result = smoke(tmp_path, "--cli-output", changed, "--skip-http")
    assert result.returncode == 1, result.stderr or result.stdout
    report = json.loads((tmp_path / "report.json").read_text())
    assert "video: output shape" in report["cli"]["error"]


@pytest.mark.parametrize("invalid_value", [1e307, True])
def test_reused_output_requires_finite_f32_numbers(tmp_path, invalid_value):
    modified = json.loads(REFERENCE.read_text())
    modified["video"][3][0] = invalid_value
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps(modified))
    result = smoke(tmp_path, "--cli-output", changed, "--skip-http")
    assert result.returncode == 1, result.stderr or result.stdout
    report = json.loads((tmp_path / "report.json").read_text())
    assert "video: output values must be finite numbers" in report["cli"]["error"]


def test_reused_output_accepts_shortest_json_for_largest_f32(tmp_path):
    modified = json.loads(REFERENCE.read_text())
    modified["video"][3][0] = 3.4028235e38
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps(modified))
    result = smoke(tmp_path, "--cli-output", changed, "--skip-http")
    assert result.returncode == 0, result.stderr or result.stdout


def test_failed_server_start_does_not_leave_a_stale_http_output(tmp_path):
    output = tmp_path / "http.json"
    output.write_bytes(REFERENCE.read_bytes())
    result = smoke(tmp_path, "--skip-cli", "--server-bin", tmp_path / "absent-server")
    assert result.returncode == 1, result.stderr or result.stdout
    assert not output.exists() or not output.read_bytes()


def test_reused_trace_reports_backend(tmp_path):
    log = tmp_path / "reused.log"
    log.write_text(
        "compute requested=Cpu scope=motubrain2.sample backend=Cpu rows=8\n"
        "motubrain2 device_linears=0 device_attention=0\n"
    )
    result = smoke(tmp_path, "--skip-cli", "--http-output", REFERENCE, "--http-log", log)
    assert result.returncode == 0, result.stderr or result.stdout
    http = json.loads((tmp_path / "report.json").read_text())["http"]
    assert http["backend"] == "Cpu"
    assert http["device_linears"] == http["device_attention"] == 0
    assert http["seconds"] is None
