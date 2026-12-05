"""Export the pinned 16 kHz Silero VAD constants and an optional CPU replay."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import numpy_helper

from tools.converter.utils.gguf import GGML_F32, GgufWriter


ONNX_SHA256 = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"
SAMPLE_RATE = 16000
FRAME_SAMPLES = 512
CONTEXT_SAMPLES = 64
HIDDEN_SIZE = 128


def export_gguf(onnx_bytes: bytes, output: Path) -> None:
    if hashlib.sha256(onnx_bytes).hexdigest() != ONNX_SHA256:
        raise ValueError(f"expected Silero ONNX SHA256 {ONNX_SHA256}")
    model = onnx.load_model_from_string(onnx_bytes)
    sample_rate_branch = next(node for node in model.graph.node if node.op_type == "If")
    graph = next(attr.g for attr in sample_rate_branch.attribute if attr.name == "then_branch")
    prefix = "If_0_then_branch__Inline_0__"
    constants = {
        node.output[0].removeprefix(prefix): node
        for node in graph.node
        if node.op_type == "Constant" and node.output[0].startswith(prefix)
    }
    shapes = {"stft.forward_basis_buffer": (258, 1, 256)}
    for layer, (out_ch, in_ch) in enumerate(((128, 129), (64, 128), (64, 64), (128, 64))):
        base = f"encoder.{layer}.reparam_conv"
        shapes[f"{base}.weight"] = (out_ch, in_ch, 3)
        shapes[f"{base}.bias"] = (out_ch,)
    for gate_source in ("ih", "hh"):
        shapes[f"decoder.rnn.weight_{gate_source}"] = (4 * HIDDEN_SIZE, HIDDEN_SIZE)
        shapes[f"decoder.rnn.bias_{gate_source}"] = (4 * HIDDEN_SIZE,)
    shapes["decoder.decoder.2.weight"] = (1, HIDDEN_SIZE, 1)
    shapes["decoder.decoder.2.bias"] = (1,)

    with tempfile.TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as scratch:
        temporary = Path(scratch) / output.name
        writer = GgufWriter(temporary)
        writer.add_meta("general.architecture", "sophon_realtime")
        writer.add_meta("general.name", "Sophon-Realtime Silero VAD")
        writer.add_meta("general.file_type", 0)
        writer.add_meta("sophon_realtime.component", "vad")
        writer.add_meta("sophon_realtime.vad.onnx_sha256", ONNX_SHA256)
        writer.add_meta("sophon_realtime.vad.sample_rate", SAMPLE_RATE)
        writer.add_meta("sophon_realtime.vad.frame_samples", FRAME_SAMPLES)
        for name, shape in shapes.items():
            tensor = next(attr.t for attr in constants[name].attribute if attr.name == "value")
            values = numpy_helper.to_array(tensor)
            if values.shape != shape or values.dtype != np.float32 or not np.isfinite(values).all():
                raise ValueError(f"{name}: expected finite F32 values with shape {shape}")
            writer.add_tensor(
                f"vad.{name}", GGML_F32, shape[::-1], values.astype("<f4", copy=False).tobytes()
            )
        writer.write()
        os.link(temporary, output)


def write_replay(onnx_bytes: bytes, output: Path) -> None:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = 1
    backend = ort.InferenceSession(onnx_bytes, options, providers=["CPUExecutionProvider"])
    sample_index = np.arange(FRAME_SAMPLES, dtype=np.int32)
    silence = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    ramp = ((sample_index % 79 - 39) / 128).astype(np.float32)
    pulse = np.where(sample_index % 31 < 15, 0.25, -0.25).astype(np.float32)
    state = np.zeros((2, 1, HIDDEN_SIZE), dtype=np.float32)
    context = np.zeros((1, CONTEXT_SAMPLES), dtype=np.float32)
    records = []
    for frame in (silence, ramp, pulse, pulse, silence):
        probability, state = backend.run(
            ["output", "stateN"],
            {
                "input": np.concatenate((context, frame[None]), axis=1),
                "state": state,
                "sr": np.asarray(SAMPLE_RATE, dtype=np.int64),
            },
        )
        context = frame[None, -CONTEXT_SAMPLES:]
        # Little-endian F32 records: frame, probability, hidden, cell, context.
        records.append(np.concatenate((frame, probability.ravel(), state.ravel(), context.ravel())))
    with output.open("xb") as file:
        np.asarray(records, dtype="<f4").tofile(file)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("gguf", type=Path)
    parser.add_argument(
        "--replay", type=Path, help="write five reference frames using ONNX Runtime CPU"
    )
    args = parser.parse_args()
    onnx_bytes = args.onnx.read_bytes()
    try:
        export_gguf(onnx_bytes, args.gguf)
    except ValueError as error:
        parser.error(f"{args.onnx}: {error}")
    if args.replay is not None:
        write_replay(onnx_bytes, args.replay)


if __name__ == "__main__":
    main()
