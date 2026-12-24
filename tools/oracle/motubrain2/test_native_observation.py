"""Fixture-sized checks for the native observation smoke driver."""

import base64
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from tools.oracle.motubrain2 import video_reference
from tools.oracle.motubrain2.native_observation import (
    admission_cases,
    check_metadata,
    compare_previews,
    difference,
    make_request,
    prediction_comparison,
    read_encoded,
    trace_report,
    validate_reuse,
)


CAMERAS = ("head_camera", "left_camera", "right_camera")
CAMERA_EXTRINSIC = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]


def test_pixel_gate_measures_rounding_and_does_not_broadcast():
    limits = {"max_abs": 1, "rmse": 0.25}
    assert difference([1] * 16, [2] + [1] * 15, limits)["passed"]
    assert not difference([1] * 16, [3] + [1] * 15, limits)["passed"]
    for expected, actual in (([], []), ([1], [1, 1])):
        with pytest.raises(ValueError, match="equal, nonempty"):
            difference(expected, actual, limits)


def test_shared_latent_still_grades_each_transports_pixels(tmp_path, monkeypatch):
    manifest = tmp_path / "components.json"
    manifest.write_text(json.dumps({"wan_vae": "vae"}))
    args = SimpleNamespace(components=manifest, official=tmp_path, threads=1)
    encoded = {"video_positions": [[0, 0, 0]] * 3, "view_ids": [0, 1, 2]}
    prediction = {"video": [[float(i)] * 48 for i in range(3)]}
    calls = []

    def decode_view(_encoder, rows, shape):
        assert shape == (1, 1, 1)
        color = int(rows[0, 0])
        calls.append(color)
        return [Image.new("RGB", (16, 16), (color,) * 3)]

    monkeypatch.setattr(video_reference, "load_encoder", lambda *_: object())
    monkeypatch.setattr(video_reference, "decode_view", decode_view)
    pixels = np.repeat(np.arange(3, dtype=np.uint8), 16 * 16 * 3)
    results = {"cli": (prediction, pixels), "http": (prediction, pixels[::-1])}
    report = {side: {"passed": True, "decoded_video": {"passed": True}} for side in results}
    compare_previews(args, encoded, results, report)
    assert calls == [0, 1, 2]
    assert report["cli"]["passed"]
    assert not report["http"]["passed"]


def test_native_trace_cannot_credit_encoder_work_to_the_sampler(tmp_path):
    log = tmp_path / "cli.log"
    lines = ("motubrain2.text device_linears=12 device_attention=3\n"
             "motubrain2.da3 reference_view=1 device_linears=22 device_attention=4\n"
             "compute requested=Auto scope=motubrain2.sample backend=Cpu rows=32\n"
             "motubrain2 device_linears=0 device_attention=0\n")
    log.write_text(lines)
    report = trace_report(log, "auto")
    assert report["backend"] == "Cpu" and report["device_linears"] == 0
    assert report["text"]["device_linears"] == 12
    assert report["da3"]["device_attention"] == 4
    log.write_text(lines.replace("Auto", "Cpu"))
    with pytest.raises(ValueError, match="used Vulkan for text"):
        trace_report(log, "cpu")


def test_native_request_keeps_explicit_noise_and_embeds_ordered_cameras(tmp_path):
    cameras = {}
    for index, camera in enumerate(CAMERAS):
        image = tmp_path / f"{camera}.png"
        Image.new("RGB", (1, 1), (50 * index, 100, 200)).save(image)
        cameras[camera] = [image.name]
    record = {
        "instruction": "打开",
        "cameras": cameras,
        "state": [0.0] * 25,
        "camera_extrinsic": CAMERA_EXTRINSIC,
    }
    path = tmp_path / "encoded.json"
    path.write_text(json.dumps({
        "features": [[[0.125, -1.1e-6]]],
        "text": [[0.01]],
        "steps": 3,
        "video_noise": [[-0.0, 2.0]],
        "action_noise": [[1.0, 0.0]],
    }), encoding="utf-8")
    encoded = read_encoded(path)
    assert set(encoded) == {"steps", "video_noise", "action_noise"}

    request = make_request(record, tmp_path, encoded, None, True)
    assert set(request) == {"observation", "steps", "video_noise", "action_noise"}
    assert request["steps"] == 3
    assert request["video_noise"] == [[-0.0, 2.0]]
    assert request["action_noise"] == [[1.0, 0.0]]
    observation = request["observation"]
    assert observation["decode_video"] is True
    assert observation["instruction"] == "打开"
    assert observation["state"] == [0.0] * 25
    assert observation["camera_extrinsic"] == CAMERA_EXTRINSIC
    assert list(observation["cameras"]) == list(CAMERAS)
    for camera, encoded_image in observation["cameras"].items():
        assert base64.b64decode(encoded_image) == (tmp_path / f"{camera}.png").read_bytes()
    del encoded["steps"]
    assert "steps" not in make_request(record, tmp_path, encoded, None, False)


def test_native_parity_allows_observed_encoder_drift_and_rejects_padding():
    encoded = {
        "video": [[1.0, 2.0], [0.0, 0.0]],
        "observed": [True, False],
        "action_valid": [[True, False]],
    }
    reference = {"video": [[1.0, 2.0], [0.25, 0.5]], "action": [[0.25, 0.0]]}
    actual = {"video": [[1.0001, 2.0], [0.25, 0.5]], "action": [[0.25, 0.0]]}
    limits = {"relative_rmse": 0.0005, "max_abs": 0.003}

    result = prediction_comparison(encoded, reference, actual, limits)
    assert result["passed"]
    assert result["observed_video"]["metrics"]["max_abs"] == pytest.approx(0.0001, abs=1e-7)
    assert result["official_observed_exact"]

    actual["action"][0][1] = 1e-8
    assert not prediction_comparison(encoded, reference, actual, limits)["passed"]


def test_metadata_requires_exact_mask_types_and_camera_order():
    fields = {
        "video_positions": [[0, 0, 0], [0, 0, 0]],
        "view_ids": [0, 1],
        "observed": [True, True],
        "action_valid": [[True, False]],
        "text_valid": [True],
        "features_valid": [True],
        "video": [[0.1], [0.2]],
    }
    actual = {**fields, "text_token_ids": [42], "observed_video": [[0.1], [0.2]]}
    prediction = {"video": [[0.1], [0.2]]}

    assert check_metadata(fields, actual, [42], prediction)["passed"]
    assert not check_metadata(fields, {**actual, "view_ids": [1, 0]}, [42], prediction)["passed"]
    assert not check_metadata(fields, {**actual, "observed": [1, 1]}, [42], prediction)["passed"]
    assert not check_metadata(fields, {**actual, "text_token_ids": [43]}, [42], prediction)["passed"]


def test_native_observed_latent_is_preserved_exactly_from_own_metadata():
    fields = {
        "video_positions": [[0, 0, 0], [1, 0, 0]],
        "view_ids": [0, 0],
        "observed": [True, False],
        "action_valid": [[True]],
        "text_valid": [True],
        "features_valid": [True],
        "video": [[0.12345], [0.0]],
    }
    prediction = {"video": [[1.00000012], [3.0]]}
    metadata = {**fields, "text_token_ids": [42], "observed_video": [[1.0000001192092896]]}
    assert check_metadata(fields, metadata, [42], prediction)["observed_video_preserved_exact"]

    metadata["observed_video"][0][0] = 1.000000238418579
    report = check_metadata(fields, metadata, [42], prediction)
    assert report["fields_exact"]["observed"]
    assert not report["observed_video_preserved_exact"]
    assert not report["passed"]


def test_saved_request_hash_must_match(tmp_path):
    request = b'{"real_request": true}\n'
    (tmp_path / "request.json").write_bytes(request)
    assert validate_reuse(tmp_path, hashlib.sha256(request).hexdigest())

    with pytest.raises(ValueError, match="SHA256"):
        validate_reuse(tmp_path, hashlib.sha256(b'{"different": true}\n').hexdigest())


def test_native_admission_probes_change_only_camera_pose_or_noise():
    observation = {
        "state": [0] * 25,
        "cameras": dict.fromkeys(CAMERAS, "AAA="),
        "camera_extrinsic": CAMERA_EXTRINSIC,
    }
    payload = {"observation": observation, "video_noise": [[1.0]], "action_noise": [[0.0]], "steps": 1}
    probes = {name: (case, status, reason) for name, case, status, reason in admission_cases(payload)}

    bad_camera = {**observation, "cameras": {**observation["cameras"], "head_camera": "!"}}
    assert probes["invalid_camera"] == ({**payload, "observation": bad_camera}, 400, "base64 PNG or JPEG")
    reflected = [[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    assert probes["invalid_pose"] == (
        {**payload, "observation": {**observation, "camera_extrinsic": reflected}},
        400,
        "finite rigid",
    )
    assert probes["invalid_noise"] == ({**payload, "action_noise": []}, 400, "Noise row counts")
