"""CPU oracle for the official GGUF streaming cache and the original 24 kHz HiFT."""

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import gguf
import numpy as np
import torch
import torch.nn.functional as F

# Import the published network definitions without constructing the CUDA-only pipeline.


def package(name):
    spec = importlib.util.find_spec(name)
    if spec is None:
        raise ImportError(f"missing {name}")
    sys.modules[name] = importlib.util.module_from_spec(spec)


package("stepaudio2")
package("stepaudio2.flashcosyvoice")
from stepaudio2.cosyvoice2.flow.decoder_dit import DiT
from stepaudio2.cosyvoice2.flow.flow import CausalMaskedDiffWithXvec
from stepaudio2.cosyvoice2.flow.flow_matching import CausalConditionalCFM
from stepaudio2.cosyvoice2.transformer.upsample_encoder_v2 import (
    UpsampleConformerEncoderV2,
)
from stepaudio2.flashcosyvoice.modules.hifigan import HiFTGenerator


def gguf_weights(path):
    return {
        t.name: torch.from_numpy(t.data.copy()) for t in gguf.GGUFReader(path).tensors
    }


def flow_model(root):
    encoder = UpsampleConformerEncoderV2(
        input_size=512,
        output_size=512,
        input_layer="linear",
        pre_lookahead_len=3,
        num_blocks=6,
        num_up_blocks=4,
        up_stride=2,
        up_scale_factor=2,
        attention_heads=8,
        linear_units=2048,
    )
    dit = DiT(
        in_channels=320,
        out_channels=80,
        hidden_size=512,
        depth=16,
        num_heads=8,
        head_dim=64,
        mlp_ratio=4.0,
    )
    flow = CausalMaskedDiffWithXvec(
        input_size=512,
        output_size=80,
        spk_embed_dim=192,
        vocab_size=6561,
        encoder=encoder,
        decoder=CausalConditionalCFM(dit),
    )
    flow.load_state_dict(
        torch.load(root / "flow.pt", map_location="cpu", weights_only=True)
    )
    return flow.eval()


def save(root, name, tensor):
    array = tensor.detach().float().contiguous().numpy()
    if not np.isfinite(array).all():
        raise ValueError(name)
    print(name, array.shape, np.linalg.norm(array), flush=True)
    array.astype("<f4").tofile(root / (name + ".f32"))


def load_hift(root):
    hift = HiFTGenerator()
    path = root / "hift.pt"
    hift.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return hift.eval()


def read_aloud(args, flow, speaker, cache, codes, name):
    """Render each free continuation for a transcript check after a code split."""
    import soundfile

    hift = load_hift(args.original / "assets/token2wav")
    tail = 8 * 480
    window = torch.from_numpy(np.hamming(2 * tail)).float()
    mels = torch.zeros(1, 80, 0)
    source = torch.zeros(1, 1, 0)
    chunks = []
    prev = None
    while codes.numel():
        last = codes.numel() < 28
        fresh, cache = flow.inference_chunk(
            codes[:28][None], speaker, cache, last_chunk=last, n_timesteps=5
        )
        for key, dim in (("conformer_att_cache", 3), ("estimator_att_cache", 4)):
            a = cache[key]
            if a.size(dim) > 402:
                cache[key] = torch.cat(
                    (a.narrow(dim, 0, 302), a.narrow(dim, -100, 100)), dim
                )
        mels = torch.cat((mels[:, :, -8:], fresh), dim=2)
        pcm, source = hift(mels, source[:, :, -tail:])
        if prev is not None:
            pcm[:, :tail] = pcm[:, :tail] * window[:tail] + prev * window[tail:]
        prev = pcm[:, -tail:]
        if not last:
            pcm = pcm[:, :-tail] if chunks else F.pad(pcm[:, :-tail], (tail, 0))
        chunks.append(pcm)
        codes = codes[28 if last else 25 :]
    samples = torch.cat(chunks, dim=1).flatten().numpy()
    assert np.isfinite(samples).all()
    print("reading samples", name, len(samples), flush=True)
    soundfile.write(args.out / (name + ".wav"), samples, 24000, subtype="PCM_16")


@torch.inference_mode()
def token2wav(args, readings=None):
    assets = args.original / "assets/token2wav"
    flow = flow_model(assets)
    cache = gguf_weights(args.gguf / "token2wav-gguf/prompt_cache.gguf")
    speaker = cache["prompt_cache.spk_cb"][None]
    conv = cache["prompt_cache.conformer_cnn_cache"].T[None]
    attn = cache["prompt_cache.conformer_att_cache"][:, None]
    cnn = (
        cache["prompt_cache.estimator_cnn_cache"]
        .view(2, 5, 16, 2, 1024)
        .permute(1, 2, 0, 4, 3)
    )
    kv = (
        cache["prompt_cache.estimator_att_cache"]
        .view(2, 5, 16, 8, 302, 128)
        .permute(1, 2, 0, 3, 4, 5)
    )
    if readings:
        for name, codes in readings.items():
            state = {
                "conformer_cnn_cache": conv,
                "conformer_att_cache": attn,
                "estimator_cnn_cache": cnn,
                "estimator_att_cache": kv,
            }
            read_aloud(args, flow, speaker, state, codes, name)
        return
    ids = (torch.arange(28) * 137 + 942) % 6561
    x = flow.input_embedding(ids[None])
    h, conv, attn = flow.encoder.forward_chunk(x, False, conv, attn)
    mu = flow.encoder_proj(h)
    save(args.out, "mu", mu)
    spk = flow.spk_embed_affine_layer(F.normalize(speaker, dim=1))
    y = mu.transpose(1, 2).contiguous()
    # forward_chunk slices a fixed noise bank at the retained attention length.
    bank = flow.decoder.rand_noise
    prefix = kv.size(4)
    save(args.out, "flow_noise", bank[:, :, prefix : prefix + 150].transpose(1, 2))
    noise = bank[:, :, prefix : prefix + y.size(2)]
    times = 1 - torch.cos(torch.linspace(0, 1, 6) * 0.5 * torch.pi)
    before = time.perf_counter()
    mel, cnn, kv = flow.decoder.solve_euler_chunk(
        noise,
        times,
        y,
        spk,
        torch.zeros_like(y),
        cnn,
        kv,
    )
    print("flow seconds", time.perf_counter() - before)
    save(args.out, "mel", mel.transpose(1, 2))
    hift = load_hift(assets)
    pitch = hift.f0_predictor(mel)
    save(args.out, "pitch", pitch)
    noise = torch.randn(1, pitch.numel() * 480, 9)
    save(args.out, "excitation_noise", noise)
    # Harmonic generator uses F0 interpolation and additive white noise.
    generator = hift.m_source.l_sin_gen
    freq = hift.f0_upsamp(pitch[:, None]).transpose(1, 2)
    sine = generator._f02sine(freq * torch.arange(1, 10).float()) * generator.sine_amp
    uv = generator._f02uv(freq)
    amplitude = uv * generator.noise_std + (1 - uv) * generator.sine_amp / 3
    excitation = torch.tanh(hift.m_source.l_linear(sine * uv + amplitude * noise))
    save(args.out, "excitation", excitation)
    before = time.perf_counter()
    pcm = hift.decode(mel, excitation.transpose(1, 2))
    print("hift seconds", time.perf_counter() - before)
    save(args.out, "waveform", pcm)
    # The pinned 1.0.6 wheel uses eight cached frames of Mel, excitation and
    # PCM. Replay its overlap including the initial silence and the last tail.
    tail = 8 * 480
    window = torch.from_numpy(np.hamming(2 * tail)).float()
    segments = [F.pad(pcm[:, :-tail], (tail, 0))]
    for index, (offset, count) in enumerate(((25, 28), (50, 28), (75, 8)), 1):
        last = index == 3
        codes = (torch.arange(offset, offset + count) * 137 + 942) % 6561
        h, conv, attn = flow.encoder.forward_chunk(
            flow.input_embedding(codes[None]), last, conv, attn
        )
        y = flow.encoder_proj(h).transpose(1, 2).contiguous()
        if last:
            save(args.out, "mu3", y.transpose(1, 2))
        noise = bank[:, :, kv.size(4) : kv.size(4) + y.size(2)]
        fresh, cnn, kv = flow.decoder.solve_euler_chunk(
            noise,
            times,
            y,
            spk,
            torch.zeros_like(y),
            cnn,
            kv,
        )
        save(args.out, f"mel{index}", fresh.transpose(1, 2))
        # Token2wav.stream crops the packed attention cache after decoding.
        if attn.shape[3] > 402:
            attn = torch.cat((attn[:, :, :, :302], attn[:, :, :, -100:]), dim=3)
            kv = torch.cat((kv[:, :, :, :, :302], kv[:, :, :, :, -100:]), dim=4)
            if index == 2:
                save(args.out, "trimmed_k", attn[0, 0, :, :201, :64].transpose(0, 1))
                save(args.out, "trimmed_dit_k", kv[0, 0, 0, :, :, :64].transpose(0, 1))
        mel = torch.cat((mel[:, :, -8:], fresh), dim=2)
        freq = hift.f0_upsamp(hift.f0_predictor(mel)[:, None]).transpose(1, 2)
        noise = torch.randn(1, freq.size(1), 9)
        save(args.out, f"excitation_noise{index}", noise)
        sine = (
            generator._f02sine(freq * torch.arange(1, 10).float()) * generator.sine_amp
        )
        uv = generator._f02uv(freq)
        amplitude = uv * generator.noise_std + (1 - uv) * generator.sine_amp / 3
        prev, excitation = (
            excitation,
            torch.tanh(hift.m_source.l_linear(sine * uv + amplitude * noise)),
        )
        excitation[:, :tail] = prev[:, -tail:]
        prev, pcm = pcm, hift.decode(mel, excitation.transpose(1, 2))
        pcm[:, :tail] = pcm[:, :tail] * window[:tail] + prev[:, -tail:] * window[tail:]
        segments.append(pcm if last else pcm[:, :-tail])
    save(args.out, "stream_pcm", torch.cat(segments, dim=1))


def s3_model(onnx_path, gguf_path):
    """Expose the pre-quantization rows and optionally replace the transformer MatMuls."""
    import onnx

    graph = onnx.load(onnx_path)
    graph.graph.output.append(
        onnx.helper.make_tensor_value_info(
            "/quantizer/project_in/Add_output_0", onnx.TensorProto.FLOAT, [1, None, 8]
        )
    )
    if not gguf_path:
        return graph.SerializeToString()
    tensors = {t.name: t for t in gguf.GGUFReader(gguf_path).tensors}
    weights = {t.name: t for t in graph.graph.initializer}
    count = 0
    for node in graph.graph.node:
        if node.op_type != "MatMul" or node.input[1] not in weights:
            continue
        name = "s3." + node.name.strip("/").rsplit("/", 1)[0].replace("/", ".")
        if not name.startswith("s3.blocks."):
            continue
        tensor = tensors[name.replace(".mlp.mlp.", ".mlp.") + ".weight"]
        matrix = gguf.quants.dequantize(tensor.data, tensor.tensor_type).T
        weight = weights[node.input[1]]
        assert list(matrix.shape) == list(weight.dims)
        weight.CopyFrom(onnx.numpy_helper.from_array(matrix, weight.name))
        count += 1
    assert count == 36
    return graph.SerializeToString()


def run(model, *features):
    import onnxruntime

    session = onnxruntime.InferenceSession(model, providers=["CPUExecutionProvider"])
    inputs = dict(
        zip(
            (x.name for x in session.get_inputs()),
            (x.numpy() for x in features),
            strict=True,
        )
    )
    return tuple(torch.from_numpy(x) for x in session.run(None, inputs))


def embed(assets, audio):
    from torchaudio.compliance import kaldi

    features = kaldi.fbank(
        audio[None], num_mel_bins=80, dither=0, sample_frequency=16000
    )
    features -= features.mean(dim=0, keepdim=True)
    return run(str(assets / "campplus.onnx"), features[None])[0]


@torch.inference_mode()
def speakers(args):
    """Check that two independent reference recordings identify their own clones."""
    import soundfile
    import torchaudio

    vectors = []
    for path in args.speakers:
        pcm, rate = soundfile.read(path, dtype="float32")
        assert pcm.ndim == 1 and np.isfinite(pcm).all()
        audio = torchaudio.functional.resample(torch.from_numpy(pcm), rate, 16000)
        vectors.append(embed(args.original / "assets/token2wav", audio))
    a, b, copy_a, copy_b = F.normalize(torch.cat(vectors))
    scores = torch.stack([copy_a, copy_b]) @ torch.stack([a, b]).T
    print("CAM++ similarities (generated rows, reference columns)", scores.tolist())
    assert scores[0, 0] > scores[0, 1] and scores[1, 1] > scores[1, 0]


@torch.inference_mode()
def reference(args):
    import soundfile
    import torchaudio
    from stepaudio2.flashcosyvoice.utils.audio import mel_spectrogram

    data, rate = soundfile.read(args.reference, dtype="float32")
    assert data.ndim == 1 and rate == 16000
    audio = torch.from_numpy(data)
    assets = args.original / "assets/token2wav"

    speaker = embed(assets, audio)
    save(args.out, "speaker", speaker)
    spec = torch.stft(
        audio, 400, 160, window=torch.hann_window(400), return_complex=True
    )
    import librosa

    filters = torch.from_numpy(librosa.filters.mel(sr=16000, n_fft=400, n_mels=128))
    mel = (filters @ spec[:, :-1].abs().square()).clamp(min=1e-10).log10()
    mel = (mel.clamp(min=mel.max() - 8) + 4) / 4
    save(args.out, "s3_mel", mel.T)
    path = assets / "speech_tokenizer_v2_25hz.onnx"
    inputs = (mel[None], torch.tensor([mel.shape[1]], dtype=torch.int32))
    codes, digits = run(s3_model(path, args.packed_reference), *inputs)
    save(args.out, "s3_digits", digits)
    if args.packed_reference:
        (original,) = run(str(path), *inputs)
        print(
            "S3 agreement with F32",
            (codes == original).sum().item(),
            "/",
            codes.numel(),
        )
    save(args.out, "s3_codes", codes)
    up = torchaudio.transforms.Resample(16000, 24000)(audio)
    prompt = mel_spectrogram(up[None]).transpose(1, 2)
    prompt = F.pad(
        prompt, (0, 0, 0, 2 * codes.shape[1] - prompt.shape[1]), mode="replicate"
    )
    save(args.out, "prompt_mel", prompt)
    flow = flow_model(assets)
    state = flow.setup_cache(F.pad(codes, (0, 3), value=4218), prompt, speaker, 5)
    save(
        args.out,
        "clone_initial",
        flow.decoder.rand_noise[:, :, : prompt.size(1)].transpose(1, 2),
    )
    save(
        args.out,
        "clone_next_noise",
        flow.decoder.rand_noise[:, :, prompt.size(1) : prompt.size(1) + 50].transpose(
            1, 2
        ),
    )
    test_codes = (torch.arange(28) * 137 + 942) % 6561
    output, _ = flow.inference_chunk(test_codes[None], speaker, state, n_timesteps=5)
    save(args.out, "clone_mel", output.transpose(1, 2))


@torch.inference_mode()
def talker(args):
    from safetensors import safe_open
    from transformers import LlamaConfig, LlamaModel

    config = LlamaConfig(
        hidden_size=768,
        intermediate_size=3072,
        num_attention_heads=12,
        num_key_value_heads=12,
        num_hidden_layers=20,
        max_position_embeddings=4096,
    )
    model = LlamaModel(config).eval()
    with safe_open(
        args.original / "model-00004-of-00004.safetensors", framework="pt"
    ) as f:
        keys = f.keys()
        weights = {k[4:]: f.get_tensor(k).float() for k in keys if k.startswith("tts.")}
    model.load_state_dict(
        {k[6:]: v for k, v in weights.items() if k.startswith("model.")}
    )

    def project(name, x):
        return F.linear(
            x,
            weights[f"projector_semantic.{name}.weight"],
            weights[f"projector_semantic.{name}.bias"],
        )

    text = args.reading or [9707, 11, 1879, 0]
    hidden = torch.from_numpy(
        np.fromfile(args.llm_hidden, "<f4").reshape(len(text), 4096)
    )
    save(args.out, "llm_hidden", hidden)
    semantic = project("linear2", project("linear1", hidden).relu())
    condition = weights["emb_text.weight"][[*text, 151692, 151687]]
    semantic = F.normalize(semantic, dim=-1)
    save(args.out, "semantic", semantic)
    condition[: len(text)] += semantic
    save(args.out, "condition", condition)
    # The published head stores the fused normalized weight transposed.
    head = next(
        torch.from_numpy(t.data.copy())
        for t in gguf.GGUFReader(args.gguf / "tts/MiniCPM-o-4_5-tts-F16.gguf").tensors
        if t.name == "head_code.0.weight"
    )
    g, v = [
        weights[f"head_code.0.parametrizations.weight.original{i}"] for i in range(2)
    ]
    save(args.out, "original_head", g * F.normalize(v, dim=1))
    cache = None

    def decode(rows, limit, minimum, carry=False):
        nonlocal cache
        x = rows[None]
        steps, ids = [], []
        # Feed the last code into KV before continuing a duplex turn.
        for i in range(limit + int(carry)):
            out = model(inputs_embeds=x, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            if i == limit:
                break
            if i == 0:
                first_hidden = out.last_hidden_state[0, -1]
            logits = out.last_hidden_state[0, -1] @ head
            steps.append(logits)
            frequency = torch.bincount(
                torch.tensor(ids[-16:], dtype=torch.long), minlength=len(logits)
            )
            penalty = torch.pow(1.05, frequency)
            scores = torch.where(logits < 0, logits * penalty, logits / penalty)
            token = int((scores[:6561] if i < minimum else scores).argmax())
            if token == 6561:
                break
            ids.append(token)
            x = weights["emb_code.0.weight"][None, None, token]
        return first_hidden, torch.stack(steps), torch.tensor(ids)

    if args.reading is not None:
        readings = {}
        for minimum in dict.fromkeys((min(5 * len(text), 50), 50)):
            cache = None
            _, _, codes = decode(condition, 96, minimum)
            name = "reading-" + str(minimum)
            readings[name] = codes
            print(name, codes.tolist(), flush=True)
        return readings
    before = time.perf_counter()
    hidden, steps, ids = decode(condition, 16, 16)
    print("talker seconds", time.perf_counter() - before)
    save(args.out, "talker_hidden", hidden)
    save(args.out, "talker_logits", steps[0])
    save(args.out, "talker_steps", steps)
    print("talker greedy", ids.tolist())
    save(args.out, "talker_ids", ids)
    cache = None
    for i in [0, 1]:
        c = torch.cat((condition[2 * i : 2 * i + 2], condition[-1:]))
        _, _, ids = decode(c, 25, 25 if i == 1 else 0, carry=True)
        print("duplex greedy", i, ids.tolist())
        save(args.out, f"duplex_ids{i}", ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("gguf", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reference", type=Path)
    mode.add_argument(
        "--speakers", nargs=4, type=Path, metavar=("A", "B", "CLONE_A", "CLONE_B")
    )
    parser.add_argument(
        "--packed-reference",
        type=Path,
        help="compare a converted S3 precision with F32",
    )
    mode.add_argument(
        "--llm-hidden", type=Path, help="spoken rows from duplex.cpp --speech"
    )
    parser.add_argument(
        "--reading",
        nargs="*",
        type=int,
        metavar="TOKEN_ID",
        help="compare greedy EOS limits for the given text IDs (default: Hello, world!)",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(17)
    torch.set_num_threads(8)
    if args.reading is not None and (
        not args.llm_hidden or any(i < 0 or i >= 151643 for i in args.reading)
    ):
        parser.error("--reading requires --llm-hidden and ordinary text token IDs")
    if args.packed_reference and not args.reference:
        parser.error("--packed-reference requires --reference")
    if args.speakers:
        speakers(args)
    elif args.llm_hidden:
        ids = talker(args)
        if ids:
            token2wav(args, ids)
    elif args.reference:
        reference(args)
    else:
        token2wav(args)
