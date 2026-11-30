"""Generate pinned Diffusers PNGs and checkpoint dumps on the validation host."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from kandinsky_image_sr import KandinskyImageSRPipeline
from kandinsky_image_sr.quantization import load_quantized_pipeline
from PIL import Image


def fixture(path, width, height):
    y, x = np.indices((height, width))
    pattern = (((x // 11 + y // 13) % 2) * 29).astype(np.int32)
    circle = (x - width / 2) ** 2 + (y - height / 2) ** 2 < (height * 0.32) ** 2
    rgb = np.stack(
        [35 + x * 133 // width + pattern, 38 + y * 140 // height + 34 * circle,
         49 + (x + y) * 120 // (width + height) + pattern], axis=-1,
    ).astype(np.uint8)
    Image.fromarray(rgb).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scale", type=int, choices=(1, 2, 4), required=True)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    start = time.perf_counter()
    if args.gguf:
        pipe = load_quantized_pipeline(str(args.bundle), args.gguf, "cuda")
    else:
        pipe = KandinskyImageSRPipeline.from_pretrained(
            str(args.bundle), dtype=torch.bfloat16, local_files_only=True,
        ).to("cuda")
    torch.cuda.synchronize()
    load_time = time.perf_counter() - start
    source = args.image or args.out / "input.png"
    if args.image is None:
        fixture(source, 257 if args.scale == 4 else 157, 113)

    records = defaultdict(int)

    def dump(name, value):
        index = records[name]
        records[name] += 1
        path = args.out / f"{name}.{index}.f32"
        value.detach().float().cpu().contiguous().numpy().astype("<f4", copy=False).tofile(path)

    if args.trace:
        encode, decode = pipe._encode, pipe._decode

        def trace_encode(pixels, device):
            dump("tile", pixels)
            encoded = encode(pixels, device)
            dump("vae.encoded", encoded)
            return encoded

        def trace_decode(corrected):
            dump("latent.corrected", corrected)
            return decode(corrected)

        pipe._encode = trace_encode
        pipe._decode = trace_decode
        pipe.vae.encoder.down_blocks[0].register_forward_hook(
            lambda module, inputs, output: dump("vae.encoder.stage0", output)
        )
        pipe.vae.decoder.register_forward_hook(
            lambda module, inputs, output: dump("vae.decoded", output)
        )
        pipe.transformer.visual_embeddings.in_layer.register_forward_pre_hook(
            lambda module, inputs: dump("dit.patches", inputs[0])
        )
        pipe.transformer.visual_embeddings.register_forward_hook(
            lambda module, inputs, output: dump("dit.embed", output)
        )
        for index in (0, 24, 49):
            pipe.transformer.visual_transformer_blocks[index].register_forward_hook(
                lambda module, inputs, output, i=index: dump(f"dit.block-{i}", output)
            )
        pipe.transformer.register_forward_hook(
            lambda module, inputs, output: dump("dit.prediction", output.squeeze(1).permute(0, 3, 1, 2))
        )

    timings = []
    for _ in range(args.repeat):
        start = time.perf_counter()
        with torch.no_grad():
            result = pipe(str(source), upscale_factor=args.scale).images[0]
            torch.cuda.synchronize()
        timings.append(time.perf_counter() - start)
    result.save(args.out / "oracle.png")
    (args.out / "oracle.json").write_text(json.dumps({
        "torch": torch.__version__, "device": torch.cuda.get_device_name(),
        "load_s": load_time, "inference_s": timings, "output": result.size,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
