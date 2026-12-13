"""Build a synthetic Drama 3 checkpoint and evaluate it with Fish Audio on CPU.

Run from the project root with .venv/bin/python tools/oracle/drama3/fixture.py.
Requires the pinned fish-speech checkout under target/drama3/fish-speech and
the official config.json + tokenizer.json under models/drama-3. No codec or
original model weights are read. Outputs stay in target/drama3/tiny.
"""

import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "models/drama-3"
ORACLE = ROOT / "target/drama3/fish-speech"
OUT = ORACLE.parent / "tiny"
PIN = "0f8a12e8a651062fdee9c33a894bdccd3a8513f1"
SEED = 42
TEXT = "你好。"


def tiny_config():
    config = json.loads((SOURCE / "config.json").read_text())
    # 128 is the smallest legal hidden width for upstream's block FP8 loader.
    # Use two blocks on the intermediate axis to exercise scaling in both axes.
    config["text_config"].update(
        hidden_size=128,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        mlp_layer_types=["moe", "moe"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        num_experts=3,
        num_experts_per_tok=2,
        intermediate_size=256,
        moe_intermediate_size=256,
        shared_expert_intermediate_size=256,
    )
    config["audio_decoder_config"].update(
        dim=128, text_dim=128, n_layer=1, shared_enrichment_layers=1,
        n_head=4, n_local_heads=2, head_dim=32, intermediate_size=256,
    )
    return config


def write_json(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")


def create_weights(config):
    import torch
    from safetensors.torch import save_file
    from fish_speech.models.text2semantic.fish_omni.backbone import FishOmniBackbone
    from fish_speech.models.text2semantic.fish_omni.tower import (
        FishOmniAudioDecoder,
        TOWER_CHECKPOINT_PREFIXES,
    )

    # Use the pinned model's real parameter shapes, without allocating it yet.
    with torch.device("meta"):
        backbone = FishOmniBackbone(config.text, dtype=torch.float32)
        tower = FishOmniAudioDecoder(config, dtype=torch.float32)

    def random_dense(name, shape):
        weight = torch.empty(shape, dtype=torch.bfloat16)
        weight.normal_(std=0.04)
        # GDN is the sole non-zero-centered RMS norm.
        if name.endswith("linear_attn.norm.weight"):
            weight.add_(1)
        return weight

    def expert(name, rows, cols):
        # The checkpoint stores one E4M3FN matrix and F32 inverse-scale grid
        # per expert projection. Distinct scales catch an incorrect block axis.
        w = torch.randn(rows, cols).mul_(64).clamp_(-448, 448)
        yield name + ".weight", w.to(torch.float8_e4m3fn)
        scales = torch.rand(rows // 128, cols // 128).add_(0.5).mul_(0.000625)
        yield name + ".weight_scale_inv", scales

    def text_weights():
        for name, param in backbone.named_parameters():
            key = name.replace("model.", "model.language_model.", 1)
            if ".experts." not in key:
                yield key, random_dense(name, param.shape)
                continue
            prefix, projection = key.rsplit(".", 1)
            count, rows, cols = param.shape
            for i in range(count):
                if projection == "w13_weight":
                    for part in ("gate_proj", "up_proj"):
                        yield from expert(f"{prefix}.{i}.{part}", rows // 2, cols)
                elif projection == "w2_weight":
                    yield from expert(f"{prefix}.{i}.down_proj", rows, cols)
                else:
                    raise ValueError(f"unexpected expert tensor {key}")

    def audio_weights():
        for name, param in tower.named_parameters():
            key = next(
                prefix + name[len(local):]
                for prefix, local in TOWER_CHECKPOINT_PREFIXES.items()
                if name.startswith(local)
            )
            yield key, random_dense(name, param.shape)

    weight_map, total = {}, 0
    for shard, weights in enumerate((text_weights(), audio_weights()), 1):
        file = f"model-{shard:05d}-of-00002.safetensors"
        tensors = dict(weights)
        save_file(tensors, OUT / file)
        total += sum(t.nbytes for t in tensors.values())
        weight_map.update(dict.fromkeys(tensors, file))
        del tensors
    write_json("model.safetensors.index.json", {
        "metadata": {"total_size": total}, "weight_map": weight_map,
    })


def run_reference(model, max_frames=2):
    import torch
    from fish_speech.models.text2semantic.fish_omni.generate import (
        build_drama3_prompt,
        generate_drama3,
    )

    cfg = model.config
    prompt = build_drama3_prompt(TEXT, model.tokenizer, cfg)
    hidden, logits, residual_logits = [], [], []

    def record_head(_module, inputs, output):
        # Semantic candidates are EOS followed by the inclusive semantic band.
        hidden.append(inputs[0][0].tolist())
        band = output[0, cfg.semantic_start_token_id:cfg.semantic_end_token_id + 1]
        logits.append([output[0, cfg.eos_token_id].item(), *band.tolist()])

    def record_codebook(_module, _inputs, output):
        residual_logits.append(output[0, :1024].tolist())

    model.backbone.lm_head.register_forward_hook(record_head)
    for head in model.audio_decoder.codebook_heads:
        head.register_forward_hook(record_codebook)

    # Top-1 plus an argmax fallback makes repeat handling deterministic, and
    # upstream masks residual codes outside the codec's legal range [0, 1024).
    model.audio_decoder.reference_sampling = "argmax"
    frames, reason = generate_drama3(
        model, prompt, max_new_tokens=max_frames, temperature=1.0,
        top_k=1, top_p=1.0, epsilon_cutoff=0.0,
    )
    steps = len(frames) + int(reason == "eos")
    if not len(frames) or len(hidden) != steps or (reason == "length" and steps != max_frames):
        raise RuntimeError(f"unexpected {reason}: {len(frames)} frames, {len(hidden)} steps")
    if max_frames == 2 and len(frames) != 2:
        raise RuntimeError("expected two greedy frames")
    winners = torch.tensor(logits).argmax(-1)
    if not torch.equal(frames[:, 1], winners[:len(frames)] - 1):
        raise RuntimeError("semantic code does not match greedy logits")
    if reason == "eos" and winners[-1].item() != 0:
        raise RuntimeError("EOS does not match greedy logits")
    # The official decode step may still run residual heads on the EOS
    # row. There is no frame for that row and no corresponding Rust logits.
    residuals = torch.tensor(residual_logits).reshape(-1, 9, 1024)[:len(frames)]
    if not torch.equal(frames[:, 2:], residuals.argmax(-1)):
        raise RuntimeError("residual code does not match legal greedy logits")
    expected = {
        "seed": SEED, "text": TEXT, "oracle": PIN, "torch": str(torch.__version__),
        "input_ids": prompt[:, 0].tolist(), "frames": frames[:, 1:].tolist(),
        "max_frames": max_frames, "finish_reason": reason,
        "hidden": hidden, "logits": logits, "residual_logits": residuals.tolist(),
    }
    reference = build_drama3_prompt(
        "  <|speaker:2|>测试。", model.tokenizer, cfg,
        prompt_texts=[" \t<|speaker:2|>你好。"],
        prompt_tokens=[torch.tensor(expected["frames"]).T],
    )
    expected["reference_prompt"] = reference.tolist()
    return expected


def prepare_reference():
    revision = subprocess.check_output(
        ["git", "-C", str(ORACLE), "rev-parse", "HEAD"], text=True,
    ).strip()
    if revision != PIN:
        raise RuntimeError(f"expected fish-speech {PIN}, found {revision}")
    sys.path.insert(0, str(ORACLE))
    sys.dont_write_bytecode = True
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["FISH_DRAMA3_FP8_EXPERTS"] = "0"
    os.environ["OMP_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)


def main():
    prepare_reference()
    import torch
    from fish_speech.models.text2semantic.fish_omni.config import FishOmniConfig
    from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel

    config = tiny_config()
    parsed = FishOmniConfig.from_dict(config)
    OUT.mkdir(parents=True, exist_ok=True)
    tokenizer = OUT / "tokenizer.json"
    source = SOURCE / "tokenizer.json"
    if not tokenizer.is_symlink():
        tokenizer.symlink_to(os.path.relpath(source, OUT))
    if not tokenizer.samefile(source):
        raise RuntimeError(f"{tokenizer} must link to {source}")
    write_json("config.json", config)
    create_weights(parsed)
    model = FishOmniModel.from_pretrained(
        OUT, devices=["cpu"], tower_device="cpu", dtype=torch.float32,
    )
    expected = run_reference(model)
    write_json("expected.json", expected)
    print("input_ids", expected["input_ids"])
    print("frames", expected["frames"])


if __name__ == "__main__":
    main()
