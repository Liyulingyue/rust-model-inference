#!/usr/bin/env python3
"""Audit the `Default` implementations in this repository.

Why this exists
---------------

`AukOptions` (TODO-050, COMPLETED_NOTES 4.26) derived a `Default` whose
values were **not a legal recipe**: `sway_sampling_coef` derived to `None`,
which means the *uniform* time grid, while the upstream entry point uses
`Some(-1.0)` -- so `..Default::default()` silently switched a render to a
different schedule. The fix was to delete the derive.

That class of bug is invisible to the compiler and to a passing test suite:
the value it produces is a perfectly valid `f32`/`Option<f32>`; it is just
not the value anyone meant. So the check has to be a **list plus a
judgement**, not a type check:

* this script prints every type that has a `Default` -- derived or written
  by hand -- together with its `Option<...>` fields;
* `--check` compares that set against the recorded baseline below and fails
  when the two differ.

The failure is the point. A new type with a `Default` must be looked at
("is its zero value a legal value of this type?") and recorded here, with
the reason, before the check goes green again. The judgements themselves are
written up in `docs/develop/COMPLETED_NOTES.md` 4.27.

Usage:
    scripts/default_audit.py            # print the audit table
    scripts/default_audit.py --check    # fail when the set drifted
"""
from __future__ import annotations

import os
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
# Skipped by **relative path**, not by name: `models/` at the repository root is
# the checkpoint directory (gigabytes), while `src/models/` is the model code
# and has to be audited.
SKIP_PATHS = {".git", "target", "node_modules", ".venv", "models", "tools", "references"}

# Every type that has a `Default`, as `<path>::<Type>`. A type with a
# `Default` whose zero value is not a legal value of that type is the
# `AukOptions` defect; the judgement for each entry is in
# `docs/develop/COMPLETED_NOTES.md` 4.27.
BASELINE = [
    "src/app/cli/types.rs::CliOptions",
    "src/app/cli/types.rs::EmbeddingOutput",
    "src/app/cli/types.rs::JevBlockInput",
    "src/app/cli/types.rs::JevQuestion",
    # Explicit upstream temperatures and the stock voice are valid without session.update.
    "src/app/duplex/minicpmo.rs::Config",
    # A new microphone unit starts with neither samples nor a video frame.
    "src/app/duplex/minicpmo.rs::Input",
    "src/app/jev/adapters/gliner2_boundary.rs::LongDocumentOptions",
    "src/app/server/api.rs::ResponsesStore",
    "src/app/server/api/think.rs::ThinkFilter",
    "src/app/server/auk.rs::AukGenerationsRequest",
    "src/app/server/auk.rs::AukKnobs",
    "src/app/server/auk.rs::AukSpeechRequest",
    "src/app/server/auk.rs::ReferenceAudio",
    "src/app/server/realtime.rs::ExtraSettings",
    "src/app/server/realtime.rs::Pcm",
    "src/app/server/realtime.rs::Playback",
    "src/app/server/realtime.rs::Settings",
    "src/app/server/realtime/transport.rs::Journal",
    "src/compute/mod.rs::ComputePolicy",
    "src/core/ngram.rs::NgramSimpleConfig",
    "src/core/scratchpad.rs::ExecutionScratchpad",
    "src/core/scratchpad.rs::KvFormat",
    "src/core/scratchpad.rs::KvLayout",
    "src/core/sentencepiece.rs::Normalizer",
    "src/core/tokenizer/mod.rs::EncodeOptions",
    "src/core/tokenizer/ugm.rs::NaiveTrie",
    "src/format/ggufrs.rs::ExportOptions",
    "src/models/ace_music/conditions.rs::Condition",
    "src/models/ace_music/plan.rs::Plan",
    "src/models/arktts/device.rs::Arena",
    "src/models/arktts/mod.rs::Sampling",
    "src/models/arktts/transformer.rs::Cache",
    "src/models/audio8/streaming.rs::Schedule",
    "src/models/bert_family/weights.rs::Bias",
    "src/models/bert_family/weights.rs::NormWithBias",
    "src/models/bitnet/slot.rs::BitLinearSlot",
    "src/models/bitnet/slot.rs::BitLinearSlotPacked",
    "src/models/breeze/tests.rs::Source",
    "src/models/breeze/transformer.rs::Cache",
    "src/models/cohere_asr_v2/alignment.rs::Alignment",
    "src/models/cohere_asr_v2/mod.rs::TranscribeOptions",
    "src/models/dflash/trunk/session.rs::DsparkDraft",
    "src/models/dots_scribe/runtime.rs::ScribeOptions",
    "src/models/diffusion/abot_world_iris/dit.rs::Kv",
    "src/models/diffusion/abot_world_iris/dit.rs::LayerCache",
    "src/models/diffusion/abot_world_iris/fantasy.rs::Cache",
    "src/models/diffusion/abot_world_iris/fantasy.rs::State",
    "src/models/diffusion/abot_world_iris/mod.rs::Control",
    "src/models/diffusion/abot_world_iris/mod.rs::Options",
    "src/models/diffusion/astronex_world/mod.rs::AstronexOptions",
    "src/models/diffusion/dreamx/mod.rs::DreamXOptions",
    "src/models/diffusion/dreamx/mod.rs::DreamXRefinerOptions",
    "src/models/diffusion/dreamx/video_vae.rs::CausalCache",
    "src/models/diffusion/fastframes_l/mod.rs::Options",
    "src/models/diffusion/kandinsky_imagesr/mod.rs::Options",
    "src/models/diffusion/ming_image/mod.rs::Options",
    # Accumulating a presentation starts with empty streams and position zero.
    "src/models/diffusion/minimax_h3/conditioning.rs::Presentation",
    # Manual defaults supply a valid sigma grid, frame count and canvas policy.
    "src/models/diffusion/minimax_h3/pipeline.rs::Options",
    # Test-only source with no metadata or tensors exercises missing inputs.
    "src/models/diffusion/minimax_h3/tests.rs::Stub",
    "src/models/diffusion/pjit/mod.rs::PjitOptions",
    "src/models/diffusion/sensenova_u1/sampler.rs::Options",
    "src/models/diffusion/sensenova_u1/trunk.rs::LayerMeta",
    "src/models/diffusion/video_generation.rs::Sampling",
    "src/models/diffusion/video_generation.rs::Solver",
    "src/models/diffusion/wan21/dit.rs::Buffers",
    "src/models/diffusion/wan21/mod.rs::Options",
    "src/models/diffusion/wan21/vae.rs::History",
    "src/models/diffusion/z_image/dit_gpu_block.rs::Timings",
    "src/models/dots/edit.rs::XVectorMode",
    "src/models/dots/generate.rs::GenerateOptions",
    "src/models/drama3/attention.rs::Attention",
    "src/models/drama3/mod.rs::Options",
    # With no pending GPU work, ticket zero is the first turn to be served.
    "src/models/edgeinstant/device/mod.rs::Schedule",
    # A new microphone has no prior observation, onset or pending turn.
    "src/models/edgeinstant/duplex.rs::Detector",
    # A reply starts unfinished with no emitted text, frame offsets or ACK.
    "src/models/edgeinstant/duplex.rs::Playback",
    # Empty, equally sized K/V queues precede the first speech frame.
    "src/models/edgeinstant/net.rs::Attention",
    "src/models/flung/config.rs::GenerationDefaults",
    "src/models/flung/model.rs::LayerCache",
    "src/models/funasr/config.rs::FunAsrConfig",
    "src/models/funasr/vad.rs::VadConfig",
    "src/models/gemma4/tests.rs::MapTensorSource",
    "src/models/gemma4/trunk/tests.rs::LinearDispatcher",
    "src/models/gliner/prompt.rs::WordSplitter",
    "src/models/gliner_boundary/raw_results.rs::EntityOrder",
    "src/models/gliner_boundary/raw_results.rs::RawShape",
    "src/models/gliner_boundary/raw_results.rs::ShapeFlags",
    "src/models/gliner_boundary/validator.rs::CompiledValidators",
    "src/models/hy_simulmt/decoder_tests.rs::Source",
    "src/models/idol/gpu.rs::Projection",
    "src/models/idol/mod.rs::Options",
    "src/models/inkling2/runtime.rs::DsparkStats",
    "src/models/inkling2/tool_calls.rs::Scanner",
    "src/models/inkling2/tool_calls.rs::State",
    "src/models/minicpm5_moe/tool_xml.rs::Parser",
    "src/models/minicpm5_moe/tool_xml.rs::Phase",
    "src/models/minicpm5_moe/tool_xml.rs::Scanner",
    # Empty K/V, waveform and carry select the first input unit or prompt prefill.
    "src/models/minicpmo/audio.rs::AudioKv",
    "src/models/minicpmo/audio.rs::AudioStream",
    "src/models/minicpmo/speech/flow.rs::Kv",
    "src/models/minicpmv/vision.rs::MiniCpmV47Scratch",
    "src/models/motubrain2/dit.rs::Kv",
    "src/models/motubrain2/dit.rs::Qkv",
    "src/models/motubrain2/dit/device/layout.rs::Inventory",
    "src/models/motubrain2/dit/device/layout.rs::Memory",
    "src/models/motubrain2/dit/device/mod.rs::Profile",
    "src/models/motubrain2/dit/device/record.rs::Counts",
    "src/models/motubrain2/dit/device/record.rs::Rms",
    "src/models/motubrain2/dit/device/schedule.rs::Cost",
    "src/models/ocria/layout/decode.rs::DecodeOptions",
    "src/models/ocria/layout/decode.rs::Grid",
    "src/models/ocria/layout/features.rs::ImgInput",
    "src/models/ocria/layout/features.rs::PageImage",
    "src/models/ocria/layout/features.rs::Proj",
    "src/models/ocria/layout/features.rs::Rules",
    "src/models/ocria/layout/mod.rs::Layout",
    "src/models/ocria/mod.rs::Options",
    "src/models/paddleocr_vl/decoder.rs::Cache",
    "src/models/paddleocr_vl/decoder.rs::DeviceCache",
    "src/models/paddleocr_vl/mod.rs::RequestCache",
    "src/models/paddleocr_vl/vision.rs::DeviceCache",
    "src/models/pivo/vocoder.rs::State",
    "src/models/qwen3/asr/model.rs::TranscriptionOptions",
    "src/models/qwen3/trunk/config.rs::Qwen3VlSwitches",
    "src/models/qwen3/trunk/tests.rs::MapTensorSource",
    "src/models/qwen3/trunk/util.rs::DecodeProfile",
    "src/models/qwen3/tts/codec/conv.rs::CausalConv1dState",
    "src/models/qwen3/tts/codec/conv.rs::ConvTranspose1dState",
    "src/models/qwen3/tts/codec/dac.rs::DacState",
    "src/models/qwen3/tts/codec/tfm.rs::WaveformTransformerState",
    "src/models/qwen35/trunk/features.rs::FeatureExtractor",
    "src/models/qwen35/trunk/qwen4_qsa.rs::QsaCache",
    "src/models/qwen35/trunk/scratch.rs::RecurrentReplay",
    # No device or prefix exists before the first successful inference.
    "src/models/qwen35/trunk/session/resident.rs::DecoderCache",
    "src/models/qwen35/trunk/session.rs::MtpGeneration",
    "src/models/qwen4/forward.rs::StageTimings",
    "src/models/qwen_drive/scene.rs::SceneMeta",
    "src/models/qwen_drive/weights.rs::HeadLinearScratch",
    "src/models/sophon_realtime/duplex.rs::Language",
    "src/models/sophon_realtime/duplex.rs::TurnAudio",
    "src/models/sophon_realtime/duplex.rs::TurnProbabilities",
    "src/models/sophon_realtime/duplex.rs::VadConfig",
    "src/models/sophon_realtime/duplex.rs::VadEvents",
    "src/models/sophon_realtime/duplex.rs::VadTiming",
    "src/models/sophon_realtime/hift.rs::HiFTStream",
    "src/models/tessera/sampler.rs::Options",
    "src/models/tessera/sampler.rs::PixelOptions",
    "src/models/thx02/input.rs::Visual",
    "src/models/thx02/runtime.rs::Usage",
    "src/models/underdog_woof/acoustic.rs::Kv",
    "src/models/unlimited_ocr/vision/device.rs::LayoutPush",
    "src/models/unlimited_svg/decoder.rs::Cache",
    "src/models/vela3/decoder.rs::DecisionUsage",
    "src/models/vibevoice_asr/generate.rs::TranscribeOptions",
    # VoxCPM2 starts each utterance without convolution history or KV.
    "src/models/voxcpm2/codec.rs::DecodeStageState",
    "src/models/voxcpm2/codec.rs::DecodeState",
    "src/models/voxcpm2/codec.rs::EncodeStageState",
    "src/models/voxcpm2/codec.rs::EncoderState",
    "src/models/voxcpm2/codec/convolution.rs::ConvContext",
    # Public OpenBMB defaults, with a fresh seed unless explicitly set.
    "src/models/voxcpm2/mod.rs::Sampling",
    "src/models/voxcpm2/network/transformer.rs::Kv",
    # Empty scratch vectors are a legal starting state; the first step resizes them.
    "src/models/voxlock/weights.rs::LstmScratch",
    "src/models/yue2/protocol.rs::SamplingConfig",
    "src/models/yue2/tests.rs::MapTensorSource",
    # The first microphone window has no previous FFT columns to reuse.
    "src/ops/audio/frontend.rs::RollingMel",
    "src/ops/generation_runtime.rs::CollectSink",
    "src/ops/generation_runtime.rs::SamplingParams",
    "src/ops/kernel/trellis/decode.rs::Window",
    "src/ops/kernel/trellis/tests.rs::Fixture",
    "src/ops/kernel/vulkan.rs::GpuConv",
    "src/ops/kernel/vulkan.rs::GpuLinear",
    "src/ops/nn.rs::Conv3dSpec",
    "src/ops/sampling.rs::Lfm2MoeSampler",
    "src/ops/sampling.rs::LlamaSampler",
    "src/prompt/jinja.rs::Options",
    "src/prompt/jinja.rs::SpecialTokens",
    "src/vulkan.rs::CommandSubmission",
    "src/vulkan.rs::ComputeCounters",
    "src/vulkan.rs::ComputeStats",
    "src/vulkan.rs::IoState",
    "src/vulkan/ops.rs::ActivationContracts",
    "src/vulkan/ops.rs::GpuMatmulMode",
    "src/vulkan/ops.rs::GpuWeightLayout",
    "src/vulkan/ops/linear_graph.rs::GraphStats",
    "src/vulkan/ops/trellis.rs::TrellisBindings",
    "tests/lfm3_synthetic.rs::Source",
    "tests/nanbeige.rs::MapTensorSource",
    "tests/qwen_image_2_1_unit.rs::TestSource",
]

DERIVE_RE = re.compile(
    r"#\[derive\((?P<attrs>[^)]*)\)\]\s*\n(?P<kw>pub(?:\([^)]*\))?\s+)?"
    r"(?P<kind>struct|enum)\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*\{"
)
MANUAL_RE = re.compile(r"impl(?:<[^>]*>)?\s+Default\s+for\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*\{")
STRUCT_RE = r"(?:pub(?:\([^)]*\))?\s+)?struct\s+{name}\s*\{{"

FIELD_RE = re.compile(
    r"^(?:pub(?:\([^)]*\))?\s+)?(?P<name>[a-z_][a-z0-9_]*)\s*:\s*(?P<ty>[^,]+),"
)


def read(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def struct_body(text: str, start: int) -> str:
    """The body of the struct whose '{' is at `start`."""
    depth = 1
    i = start
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out)


def fields_of(text: str, name: str) -> list[tuple[str, str]]:
    match = re.search(STRUCT_RE.format(name=re.escape(name)), text)
    if not match:
        return []
    fields = []
    for line in struct_body(text, match.end()).splitlines():
        line = line.split("//")[0].strip()
        if not line or line.startswith("#["):
            continue
        found = FIELD_RE.match(line)
        if found:
            fields.append((found.group("name"), found.group("ty").strip()))
    return fields


def source_files() -> list[pathlib.Path]:
    out = []
    for base, dirs, files in os.walk(ROOT):
        rel_dir = pathlib.Path(base).relative_to(ROOT)
        # Skip by relative path: the top-level `models/` is the checkpoint
        # directory, `src/models/` is code and must be audited.
        dirs[:] = [
            d
            for d in dirs
            if d not in {".git", "target", "node_modules", ".venv"}
            and not (not rel_dir.parts and d in SKIP_PATHS)
        ]
        for fname in sorted(files):
            if fname.endswith(".rs"):
                out.append(pathlib.Path(base) / fname)
    return sorted(out)


def audit() -> dict[str, dict]:
    """`<path>::<Type>` -> {"kind": ..., "options": [(field, type), ...]}."""
    found: dict[str, dict] = {}
    for path in source_files():
        rel = path.relative_to(ROOT).as_posix()
        text = read(path)
        names: list[tuple[str, str]] = []
        for match in DERIVE_RE.finditer(text):
            # The attributes are comma-separated; the spaces after the commas
            # are part of the split, so strip before looking for `Default`.
            # (Getting this wrong makes every `#[derive(Debug, Default)]` look
            # like it does not derive `Default`.)
            attrs = [part.strip() for part in match.group("attrs").split(",")]
            if "Default" not in attrs:
                continue
            names.append((match.group("name"), "derived"))
        for match in MANUAL_RE.finditer(text):
            names.append((match.group("name"), "manual"))
        for name, kind in names:
            options = [
                (field, ftype)
                for field, ftype in fields_of(text, name)
                if ftype.startswith("Option<")
            ]
            found[f"{rel}::{name}"] = {"kind": kind, "options": options}
    return found


def main() -> int:
    found = audit()
    if "--check" in sys.argv:
        baseline = set(BASELINE)
        current = set(found)
        added = sorted(current - baseline)
        removed = sorted(baseline - current)
        if added or removed:
            print("::error::the set of types with a `Default` changed, and every one of "
                  "them needs a judgement")
            if added:
                print("::error::these types are new (or were renamed) -- look at each "
                      "one's zero value, then add it to BASELINE in "
                      "scripts/default_audit.py with the reason:")
                for entry in added:
                    print(f"  + {entry}  ({found[entry]['kind']})")
            if removed:
                print("::error::these types no longer have a `Default` -- remove them "
                      "from BASELINE in scripts/default_audit.py:")
                for entry in removed:
                    print(f"  - {entry}")
            print("::error::the judgements are written up in "
                  "docs/develop/COMPLETED_NOTES.md 4.27")
            return 1
        print(f"the `Default` set matches the baseline ({len(baseline)} types)")
        return 0

    for entry in sorted(found):
        info = found[entry]
        options = ", ".join(f"{field}: {ftype}" for field, ftype in info["options"])
        print(f"{entry}  [{info['kind']}]" + (f"  options: {options}" if options else ""))
    print(f"\n{len(found)} types with a `Default`")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
