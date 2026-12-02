# `openjev` — Qwen3.5 + 3-class NLI head

> 协议/工具侧的 OpenJEV 对照（`--jev` CLI 与 HTTP 入口）见
> [`jev.md`](../usage/jev.md) §11；本文只记录 `openjev/` **模型** 的适配。

`openjev/` is `Qwen/Qwen3.5` (0.8B / 2B / 4B / 35B-A3B) finetuned as an NLI
cross-encoder over `(premise, hypothesis)` pairs. The repo ships only HF
safetensors + a custom `modeling_openjev.py`; the GGUF has to be composed
in-engine from a base Qwen3.5 GGUF (e.g. `unsloth/Qwen3.5-0.8B-GGUF`) plus
the HF classifier head.

This entry records what we wired up. How to convert and run it, and the
current numerical limits are in [usage/openjev-nli.md](../usage/openjev-nli.md).

## What we built

### 1. `tools/converter/openjev/convert_openjev.py`

HF safetensors → GGUF converter. Takes:

* `--base-gguf` — a vanilla Qwen3.5 GGUF (`general.architecture=qwen35`).
* `--hf-checkpoint` — a HF directory with `config.json` + `model*.safetensors`
  holding `score.weight` of shape `[num_labels, hidden_size]` in BF16.
* `--output` — destination GGUF path.

It copies every backbone tensor verbatim and appends:

| tensor | shape | dtype | origin |
| --- | --- | --- | --- |
| `cls.output.weight` | `[hidden_size, num_labels]` | F32 | transposed from HF `score.weight` (BF16 → F32 + shape swap so the existing `qwen3::trunk::weights::score_logits` path works without changes) |
| `cls.output.bias` | `[num_labels]` | F32 | all-zero (HF `score` has no bias; matches llama.cpp rerank packer contract that the zero-bias head is part of the model) |

The converter writes metadata mirroring the HF config:

```
qwen35.pooling_type                       = 3   (last token)
qwen35.classifier.label_strings           = ["contradiction", "entailment", "neutral"]
qwen35.classifier.label_indices           = [0, 1, 2]
qwen35.classifier.nli_template             = "Premise: {premise}\nHypothesis: {hypothesis}"
qwen35.classifier.problem_type             = "single_label_classification"
qwen35.classifier.pad_token_id            = 248044
```

`label_strings` + `label_indices` are written as parallel GGUF arrays
(GGUF arrays only carry scalars — a `{0: "contradiction"}` dict would
have to flatten to two parallel arrays). The Rust loader reads them as
parallel arrays when present.

### 2. `qwen35::trunk::HybridTrunk` + `Qwen35Session` adapter

* New optional `cls_score: Option<Weight<'a>>` + `cls_score_bias: Vec<f32>`
  fields on `HybridTrunk`, loaded from `m_clip.output.weight` /
  `m_clip.output.bias` (matching the `qwen3` rerank path).
* `HybridTrunk::is_classifier()` / `score_logits(&[last_hidden]) ->
  Vec<f32>` mirror the `qwen3` equivalents; `score_logits` quantises
  the hidden state to Q8_0 and dispatches to the F32 matmul, then adds
  `cls_score_bias` if present.
* `Qwen35Session::forward_classify(token_ids, positions)` runs the full
  causal prefill, **reads the last non-pad token's post-RMSNorm hidden
  state** from `scratch.normed_buf`, and projects through
  `cls_score` + `cls_score_bias`.
  The `last_hidden(1)` method on `Qwen35Session` returns the FIRST row
  of `normed_buf` — wrong for NLI where the prefix
  `"Premise: ..."` is identical across samples and would force the same
  logits every call. `forward_classify` reads the LAST row directly via
  `scratch.normed_buf[(n-1)*n_embd..]`.
* `forward::qwen35::trunk::run_classify_qwen35_with_batch` is the
  free-function wrapper used by `examples/test_openjev_nli.rs`. It
  builds a fresh `Qwen35Model` + `Qwen35Session` per call, runs
  `forward_classify`, and returns the raw per-class logits.

### 3. `tools/converter/utils/gguf.py` reader fixes

While writing the converter two small reader fixes were needed:

* Added `GGUF_T_INT32 = 5` and `GGUF_T_FLOAT32 = 6` type ids — the
  existing reader only supported `UINT32` / `INT64` / `FLOAT64`. The
  base Qwen3.5 GGUF includes a `general.base_model.count` int32 array
  that previously raised "unsupported metadata type 5".
* The `Safetensors` reader no longer pretends to be a context manager;
  callers do `st = open_safetensors(path); st.get(name).raw`.

### 4. `examples/test_openjev_nli.rs`

End-to-end smoke test. Loads the converted GGUF, tokenizes four
`(premise, hypothesis)` pairs with `add_special=false` + the
`nli_template` from the config, calls
`run_classify_qwen35_with_batch`, applies softmax, prints per-class
probabilities and the argmax.
