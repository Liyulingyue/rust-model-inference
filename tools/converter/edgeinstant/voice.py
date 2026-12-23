"""Pack the release Talker, streaming codec and both turn heads in one GGUF."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from tools.converter.edgeinstant.convert import REVISION, checked
from tools.converter.utils.gguf import GGML_F32, GgufWriter, open_safetensors

UPSAMPLE = {f"codec.upsample.{i}.0.conv.weight": 2 for i in range(2)}
UPSAMPLE.update({f"codec.decoder.{i}.block.1.conv.weight": r
                 for i, r in enumerate((8, 5, 4, 3), 1)})


def matrix_shape(name, shape):
    if name in UPSAMPLE:
        channels, outputs, size = shape
        stride = UPSAMPLE[name]
        if size not in (stride, 2 * stride):
            raise ValueError("Unexpected transposed convolution overlap")
        return outputs * stride, channels * (size // stride)
    if len(shape) == 3 and name.endswith(".weight"):
        outputs, channels, size = shape
        return outputs, size * channels
    return tuple(shape[-1:]) if len(shape) == 3 and shape[:2] == [1, 1] else tuple(shape)


def pack(name, values):
    # Time-major im2col. For a transposed convolution each time step emits
    # stride consecutive rows, using the previous and current input together.
    if name in UPSAMPLE:
        channels, outputs, size = values.shape
        stride = UPSAMPLE[name]
        x = values.reshape(channels, outputs, size // stride, stride)
        return x[:, :, ::-1, :].transpose(3, 1, 2, 0).reshape(stride * outputs, -1)
    if values.ndim == 3 and name.endswith(".weight"):
        return values.transpose(0, 2, 1).reshape(len(values), -1)
    return values


def payload(src, key):
    tensor = src.get(key)
    if tensor.dtype == "BF16":
        data = (np.frombuffer(tensor.raw, "<u2").astype("<u4") << 16).view("<f4")
    elif tensor.dtype == "F32":
        data = np.frombuffer(tensor.raw, "<f4")
    else:
        raise ValueError(f"Unsupported source type {tensor.dtype}")
    yield pack(key, data.reshape(tensor.shape)).tobytes()


def convert(root, output):
    config = json.loads(checked(root, "config.json").read_bytes())
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        writer = GgufWriter(temp)
        writer.add_meta("general.architecture", "edgeinstant_voice")
        writer.add_meta("general.name", "EdgeIn-Omni-2B voice")
        writer.add_meta("edgeinstant.revision", REVISION)
        writer.add_meta("edgeinstant.reply_prompt", config["duplex_config"]["reply_prompt"])
        for file, prefix in [("model-duplex", ""), ("decision", "decision.")]:
            source = open_safetensors(checked(root, file + ".safetensors"))
            for name, info in sorted(source.header.items()):
                if name == "__metadata__":
                    continue
                if name.startswith(("talker.residual_predictor.code_embeddings.",
                                    "talker.residual_predictor.q0_embedding.")):
                    # Embeddings are tied to the Talker history codebooks.
                    index = 0 if "q0_embedding" in name else 1 + int(name.split(".")[-2])
                    if source.get(name).raw != source.get(f"talker.codec_history_embeddings.{index}.weight").raw:
                        raise ValueError(f"Untied residual embeddings at {index}")
                    continue
                shape = matrix_shape(name, info["shape"])
                writer.add_tensor_chunks(prefix + name, GGML_F32, shape[::-1], int(np.prod(shape)) * 4,
                                         lambda src=source, key=name: payload(src, key))
        writer.write()
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    opts = p.parse_args()
    convert(opts.root, opts.output)
