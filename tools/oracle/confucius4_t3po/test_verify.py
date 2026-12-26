import json
import sys

import numpy as np
import pytest

from tools.oracle.confucius4_t3po.verify import dispatch, greedy, main, scores


def test_wait_masks_both_stop_tokens_and_penalizes_each_id_once():
    logits = np.zeros(152064)
    logits[[151643, 151645, 40, 41]] = [11, 12, 10.6, 10]
    case = dict(name="wait", ids=[40, 40], replay=[40, 151645])
    assert greedy(logits, case, 0) == 40
    assert greedy(logits, case, 1) == 151645
    assert logits.argmax() == 151645


def test_metrics_measure_drift_even_when_the_same_token_wins():
    x = np.arange(152064, dtype=float) / 152064
    result = scores(x, 1.01 * x)
    assert result["reference"] == result["actual"]
    assert result["rel_l2"] == pytest.approx(0.01)
    assert result["cosine"] == pytest.approx(1)
    assert result["kl"] > 0
    for bad in (x[:-1], x * np.nan, np.zeros_like(x)):
        with pytest.raises(ValueError):
            scores(x, bad)


def test_strict_vulkan_requires_submissions_and_no_host_projection(tmp_path):
    log = tmp_path / "trace"
    gpu = "scope=host_linear backend=Vulkan op=q\n"
    stats = "ComputeStats { submissions: 2 }\n"
    log.write_text(gpu + stats)
    assert dispatch(log, "vulkan")["submissions"] == 2
    for text in (gpu, stats, gpu + stats + "scope=host_linear backend=Cpu op=k"):
        log.write_text(text)
        with pytest.raises(ValueError):
            dispatch(log, "vulkan")


def test_auto_can_fall_back_but_must_submit_device_work_it_claims(tmp_path):
    log = tmp_path / "trace"
    cpu = "scope=host_linear backend=Cpu op=k\n"
    gpu = "scope=host_linear backend=Vulkan op=q\n"
    stats = "ComputeStats { submissions: 3 }\n"
    log.write_text(cpu)
    assert dispatch(log, "auto")["submissions"] == 0
    log.write_text(cpu + gpu + stats)
    assert dispatch(log, "auto")["submissions"] == 3
    for text in (cpu + gpu, cpu + stats):
        log.write_text(text)
        with pytest.raises(ValueError):
            dispatch(log, "auto")


def test_mismatched_inputs_cannot_overwrite_a_reference(tmp_path, monkeypatch, capsys):
    cases = tmp_path / "cases.json"
    cases.write_text("[]")
    stamp = tmp_path / "f32/llama/inputs.json"
    stamp.parent.mkdir(parents=True)
    stamp.write_text(json.dumps({"kv": "f16"}))
    argv = ["verify", str(cases), str(tmp_path), str(tmp_path), "--kv", "f32"]
    for option, message in [("--reference", "different GGUF"), ("--hf", "hf_reference.py")]:
        monkeypatch.setattr(sys, "argv", [*argv, option, str(tmp_path)])
        with pytest.raises(SystemExit) as err:
            main()
        assert err.value.code == 2 and message in capsys.readouterr().err
    assert json.loads(stamp.read_text()) == {"kv": "f16"}
