"""Real Qwen3-VL reference. Loading one decoder layer at a time avoids a 120 GB allocation."""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import Qwen2TokenizerFast, Qwen3VLConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLModel,
    Qwen3VLTextDecoderLayer,
    Qwen3VLTextRotaryEmbedding,
    Qwen3VLVisionModel,
    Qwen3VLVisionRotaryEmbedding,
)

from .checkpoint import Checkpoint, read, write


def mixed_inputs(checkpoint):
    """Video with sound, preceded by audio and followed by a still.

    The 25-frame clip yields three samples, so its last sample is repeated
    and its final timestamp differs from that of a full two-frame pair.
    """
    from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VATextEncoderStep
    from transformers import Qwen2VLImageProcessorFast, Qwen3VLVideoProcessor

    from .media import references

    folder = checkpoint.root / "FL2VA/processor"
    processor = SimpleNamespace(
        image_processor=Qwen2VLImageProcessorFast.from_pretrained(folder),
        video_processor=Qwen3VLVideoProcessor.from_pretrained(folder),
    )
    refs = references()
    step = MiniMaxH3Ref2VATextEncoderStep()
    return refs, step._gather_vision_features(processor, refs, 24)


def mixed_layout(out, refs, tags):
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3Ref2VAPrepareLayoutStep

    # Only the shapes enter this official helper. Target canvas 32x64,
    # 39 frames, two stereo audio tracks (4 and 3 latents per side).
    layout = MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence(
        torch.tensor(tags),
        refs,
        [torch.empty(1, 24, 7, 2, 4), torch.empty(1, 24, 1, 2, 2)],
        [torch.empty(8, 32), torch.empty(6, 32)],
        12,
        4,
        2,
        65,
        (1, 2, 2),
        2,
        2,
        0,
    )
    for name, value in zip(("positions", "tags", "video_indices", "audio_indices"), layout):
        write(out, name, value)


def resized_inputs(root, out):
    import numpy as np
    from PIL import Image
    from transformers import Qwen2VLImageProcessorFast

    image = Image.fromarray((np.arange(32 * 64 * 3) % 251).astype(np.uint8).reshape(32, 64, 3))
    processor = Qwen2VLImageProcessorFast.from_pretrained(root / "FL2VA/processor")
    batch = processor(images=[image], return_tensors="pt")
    assert batch.image_grid_thw.tolist() == [[1, 12, 24]]
    write(out, "resize.patches", batch.pixel_values)
    anchor = image.resize((96, 64), Image.Resampling.LANCZOS)
    follower = image.resize((128, 64), Image.Resampling.LANCZOS).crop((16, 0, 112, 64))
    for name, picture in [("anchor", anchor), ("follower", follower)]:
        write(out, "resize." + name, torch.from_numpy(np.array(picture)).float() / 255.0)


def vision(
    checkpoint, out, cfg, images=0, mixed=False, *, vision_fp64=False, resize_test=False, keyframes=()
):
    with torch.device("meta"):
        model = Qwen3VLVisionModel(cfg).eval()
    model.rotary_pos_emb = Qwen3VLVisionRotaryEmbedding(cfg.hidden_size // cfg.num_heads // 2)
    state = {k: checkpoint.get("vision." + k).reshape(v.shape) for k, v in model.state_dict().items()}
    model.load_state_dict(state, strict=True, assign=True)
    # A deterministic RGB pattern. No resizing is needed at this resolution.
    image = (torch.arange(256 * 256 * 3) % 251).view(256, 256, 3).to(torch.uint8)
    if mixed:
        refs, (features, _, _, _) = mixed_inputs(checkpoint)
        refs[-1].image.save(out / "reference.png")
        # Concatenate in presentation order. Vision attention is segmented
        # at each temporal patch and cannot cross a reference boundary.
        batch = SimpleNamespace(
            pixel_values=torch.cat([features["pixel_values_videos"], features["pixel_values"]]),
            image_grid_thw=torch.cat([features["video_grid_thw"], features["image_grid_thw"]]),
        )
        assert batch.image_grid_thw.tolist() == [[2, 2, 4], [1, 16, 16]]
    elif images:
        from PIL import Image
        from transformers import Qwen2VLImageProcessorFast

        processor = Qwen2VLImageProcessorFast.from_pretrained(checkpoint.root / "FL2VA/processor")
        # Different pixels make swapping the two anchors observable.
        pictures = keyframes or [
            Image.new("RGB", (32, 32), color) for color in [(56, 103, 187), (213, 137, 62)][:images]
        ]
        if resize_test:
            # Exercise both non-integer Lanczos axes before Qwen's own resize.
            # A flat anchor cannot expose a difference in interpolation.
            import numpy as np

            y, x = np.indices((47, 83))
            rgb = np.stack((x * 3, y * 5, (x // 5 + y // 7) % 2 * 255), axis=-1)
            original = Image.fromarray(rgb.astype(np.uint8))
            original.save(out / "source.png")
            # The FL2VA keyframe fills the 32x32 target. Ref2VA aligns
            # each axis independently after scaling the short edge to 32.
            size = (64, 32) if checkpoint.variant == "ref2va" else (32, 32)
            pictures[0] = original.resize(size, Image.Resampling.LANCZOS)
        for picture, name in zip(pictures, ("reference.png", "last.png")[:images], strict=True):
            picture.save(out / name)
        batch = processor(images=pictures, return_tensors="pt")
    else:
        from transformers import Qwen2VLImageProcessor

        processor = Qwen2VLImageProcessor.from_pretrained(checkpoint.root / "FL2VA/processor")
        batch = processor(images=[image.numpy()], return_tensors="pt")
    if keyframes:
        # The processor chooses a grid for the supplied image dimensions.
        assert batch.image_grid_thw.shape == (images, 3)
        assert batch.image_grid_thw.prod(dim=1).sum().item() == batch.pixel_values.size(0)
    elif not mixed:
        expected = [1, 12, 24] if resize_test and checkpoint.variant == "ref2va" else [1, 16, 16]
        assert batch.image_grid_thw.tolist() == [expected] * max(1, images)
    write(out, "vision.input", batch.pixel_values)
    start = time.perf_counter()
    pixels = batch.pixel_values
    if vision_fp64:
        # Only the ViT changes precision. write() serializes F32 tensors
        # before the first text layer consumes the merged and DeepStack rows.
        model.double()
        pixels = pixels.double()
    merged, deep = model(pixels, batch.image_grid_thw)
    print({"vision_s": time.perf_counter() - start})
    write(out, "vision.merged", merged)
    for i, value in enumerate(deep):
        write(out, f"vision.deep.{i}", value)


def text(checkpoint, out, config, prompt, start, stop, images=0, mixed=False):
    cfg = config.text_config
    tokenizer = Qwen2TokenizerFast.from_pretrained(checkpoint.root / "FL2VA/tokenizer")
    if mixed:
        from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VATextEncoderStep

        refs, (features, sizes, counts, stamps) = mixed_inputs(checkpoint)
        ids, tags = MiniMaxH3Ref2VATextEncoderStep._build_presentation(
            tokenizer, prompt, refs, sizes, counts, stamps
        )
        mixed_layout(out, refs, tags)
        pos, _ = Qwen3VLModel.get_rope_index(
            SimpleNamespace(config=config),
            torch.tensor([ids]),
            image_grid_thw=features["image_grid_thw"],
            video_grid_thw=features["video_grid_thw"],
        )
        visual = (torch.tensor(ids) == config.image_token_id) | (torch.tensor(ids) == config.video_token_id)
    elif images:
        from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VATextEncoderStep
        from diffusers.modular_pipelines.minimax_h3.references import MiniMaxH3ImageReference
        from PIL import Image
        from transformers import Qwen2VLImageProcessorFast

        refs = [
            MiniMaxH3ImageReference(image=Image.open(out / name).convert("RGB"))
            for name in ("reference.png", "last.png")[:images]
        ]
        processor = Qwen2VLImageProcessorFast.from_pretrained(checkpoint.root / "FL2VA/processor")
        encoder = MiniMaxH3Ref2VATextEncoderStep()
        features, sizes, counts, stamps = encoder._gather_vision_features(
            SimpleNamespace(image_processor=processor), refs, 24
        )
        ids, tags = encoder._build_presentation(tokenizer, prompt, refs, sizes, counts, stamps)
        pos, _ = Qwen3VLModel.get_rope_index(
            SimpleNamespace(config=config),
            torch.tensor([ids]),
            image_grid_thw=features["image_grid_thw"],
        )
        visual = torch.tensor(ids) == config.image_token_id
    else:
        ids = tokenizer(prompt, add_special_tokens=False).input_ids
        tags = [1] * len(ids)
        pos = torch.arange(len(ids))[None]
    (out / "tokens.json").write_text(
        json.dumps({"prompt": prompt, "ids": ids, "tags": tags, "positions": pos.tolist()})
    )
    print("tokens", ids, flush=True)
    if start:
        x = read(out, f"text.{start}").reshape(1, len(ids), -1)
    else:
        x = checkpoint.get("text.embed_tokens.weight", ids)[None]
        if images or mixed:
            x[0, visual] = read(out, "vision.merged").view(-1, 5120)
        write(out, "text.0", x)
    cfg._attn_implementation = "sdpa"
    rotary = Qwen3VLTextRotaryEmbedding(cfg)(x, pos)
    mask = torch.full((len(ids), len(ids)), -torch.inf).triu(1)[None, None]
    elapsed = 0.0
    for i in range(start, stop):
        with torch.device("meta"):
            block = Qwen3VLTextDecoderLayer(cfg, i).eval()
        state = {k: checkpoint.get(f"text.layers.{i}.{k}") for k in block.state_dict()}
        block.load_state_dict(state, strict=True, assign=True)
        then = time.perf_counter()
        x = block(x, rotary, attention_mask=mask, position_ids=pos)
        if (images or mixed) and i < 3:
            x[0, visual] += read(out, f"vision.deep.{i}").view(-1, 5120)
        elapsed += time.perf_counter() - then
        write(out, f"text.{i + 1}", x)
        del state, block
    print({"text_s": elapsed, "layers": stop - start})


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--format", default="q8_0")
    parser.add_argument("--component", choices=["vision", "text", "resize"], required=True)
    refs = parser.add_mutually_exclusive_group()
    refs.add_argument("--with-image", dest="images", action="store_const", const=1, default=0)
    refs.add_argument("--pair", dest="images", action="store_const", const=2)
    refs.add_argument("--mixed", action="store_true")
    parser.add_argument("--prompt", default="A cat")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=50)
    args = parser.parse_args()
    torch.set_num_threads(8)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.component == "resize":
        resized_inputs(args.model_dir, args.out)
        return
    checkpoint = Checkpoint(args.model_dir, args.format)
    config = Qwen3VLConfig.from_pretrained(args.model_dir / "FL2VA/text_encoder")
    if args.component == "vision":
        vision(checkpoint, args.out, config.vision_config, args.images, args.mixed)
    else:
        text(checkpoint, args.out, config, args.prompt, args.start, args.stop, args.images, args.mixed)


if __name__ == "__main__":
    main()
