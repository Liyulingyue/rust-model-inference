"""Pack the two official voice-reference ONNX checkpoints for native inference.

ONNX is only a weight source. No Python or ONNX runtime is needed for inference.
"""

import argparse
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path

import gguf
import numpy as np
import onnx
from librosa.filters import mel
from onnx.numpy_helper import to_array
from torchaudio.transforms import Resample

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.gguf import quantize_q8_0
from utils.kquants import K_ENCODERS, quantize_k


def load(path):
    pins = Path(__file__).parents[2] / "oracle/minicpmo/pins.json"
    info = json.loads(pins.read_text())["assets/token2wav/" + path.name]
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != info["sha256"]:
            raise ValueError(f"Unexpected reference checkpoint: {path.name}")
    graph = onnx.load(path).graph
    return graph.node, {t.name: to_array(t) for t in graph.initializer}


def layer_name(node):
    name = node.name.strip("/").rsplit("/", 1)[0]
    return re.sub(r"(layer[12]|shortcut|mlp)/\1\.", r"\1.", name).replace("/", ".")


def speaker(path):
    nodes, weights = load(path)
    result = {k: v for k, v in weights.items() if k.startswith("xvector.")}
    # The export folded BatchNorm into preceding biasless convolutions.
    # Recreate its affine result for the shared CAM++ loader.
    for node in nodes:
        if node.op_type != "Conv" or not node.input[1].startswith("onnx::"):
            continue
        name = layer_name(node)
        result[name + ".weight"] = weights[node.input[1]]
        bias = weights[node.input[2]]
        if name.startswith("head."):
            bn = name.replace("conv", "bn").replace("shortcut.0", "shortcut.1")
        elif name == "xvector.tdnn.linear":
            bn = "xvector.tdnn.nonlinear.batchnorm"
        elif name == "xvector.transit3.linear":
            bn = "xvector.out_nonlinear.batchnorm"
        elif name.endswith(".linear1"):
            bn = name.removesuffix(".linear1") + ".nonlinear2.batchnorm"
        else:
            raise ValueError(name)
        result[bn + ".bias"] = bias
        result[bn + ".weight"] = np.ones_like(bias)
        result[bn + ".running_mean"] = np.zeros_like(bias)
        result[bn + ".running_var"] = np.full_like(bias, 1 - 1e-5)
    for k, v in result.items():
        yield "dotstts.speaker." + k, v


def tokenizer(path):
    nodes, w = load(path)
    for node in nodes:
        name = "s3." + layer_name(node)
        if node.op_type == "Conv":
            yield name + ".weight", w[node.input[1]]
            if len(node.input) == 3:
                yield name + ".bias", w[node.input[2]]
        elif node.op_type == "LayerNormalization":
            yield name + ".weight", w[node.input[1]]
            yield name + ".bias", w[node.input[2]]
        elif node.op_type == "MatMul" and node.input[1] in w:
            yield name + ".weight", w[node.input[1]].T
        elif node.op_type == "Add" and node.input[0] in w:
            yield name + ".bias", w[node.input[0]]


def projection(matrix, outtype):
    if outtype in K_ENCODERS or outtype == "q8_0":
        data = (
            quantize_q8_0(matrix) if outtype == "q8_0" else quantize_k(outtype, matrix)
        )
        return np.frombuffer(data, dtype=np.uint8).reshape(matrix.shape[0], -1)
    return gguf.quants.quantize(matrix, gguf.GGMLQuantizationType[outtype.upper()])


def convert(source, output, outtype):
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / output.name
        writer = gguf.GGUFWriter(path, "minicpmo_reference")
        for name, value in speaker(source / "campplus.onnx"):
            writer.add_tensor(name, np.ascontiguousarray(value, dtype=np.float32))
        # Only quantize the transformer projections. Keep the speaker, convolutions,
        # normalization, ternary quantizer and acoustic frontend in F32.
        count = 0
        for name, value in tokenizer(source / "speech_tokenizer_v2_25hz.onnx"):
            value = np.ascontiguousarray(value, dtype=np.float32)
            if (
                name.startswith("s3.blocks.")
                and name.endswith(".weight")
                and value.ndim == 2
            ):
                count += 1
                writer.add_tensor(
                    name,
                    projection(value, outtype),
                    raw_dtype=gguf.GGMLQuantizationType[outtype.upper()],
                )
            else:
                writer.add_tensor(name, value)
        if count != 36:
            raise ValueError(f"Expected 36 S3 projections, got {count}")
        writer.add_tensor("s3.filters", mel(sr=16000, n_fft=400, n_mels=128))
        writer.add_tensor(
            "prompt.resample", Resample(16000, 24000).kernel.squeeze(1).numpy()
        )
        writer.add_tensor(
            "prompt.filters", mel(sr=24000, n_fft=1920, n_mels=80, fmax=8000)
        )
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        path.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="original assets/token2wav directory")
    parser.add_argument("output", type=Path, help="token2wav-gguf/reference.gguf")
    parser.add_argument(
        "--outtype", choices=("f32", "f16", "bf16", "q8_0", *K_ENCODERS), default="f32"
    )
    args = parser.parse_args()
    convert(args.source, args.output, args.outtype)
