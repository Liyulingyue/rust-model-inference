# `openjev` 用法 — Qwen3.5 + 3-class NLI head

`openjev/` 是 `Qwen/Qwen3.5`（0.8B / 2B / 4B / 35B-A3B）在 `(premise, hypothesis)`
对上微调出的 NLI cross-encoder。仓库只发布 HF safetensors + 自定义的
`modeling_openjev.py`；GGUF 需要在引擎里由一个基础 Qwen3.5 GGUF
（例如 `unsloth/Qwen3.5-0.8B-GGUF`）加上 HF 分类头拼出来。

协议与工具侧的 OpenJEV 对照（`--jev` CLI 与 HTTP 入口）见
[jev.md](jev.md) §11；`openjev/` **模型** 的实现笔记见
[开发说明](../develop/openjev-nli.md)。

## 1. 转换 GGUF

`tools/converter/openjev/convert_openjev.py` 把 HF 分类头接到基础 GGUF 上：

```bash
.venv/bin/python -m tools.converter.openjev.convert_openjev \
  --base-gguf "$BASE_DIR/Qwen3.5-0.8B-Q8_0.gguf" \
  --hf-checkpoint "$HF_DIR" \
  --output "$OUT_DIR/openjev-qwen35-0.8b.gguf"
```

`--base-gguf` 是常规 Qwen3.5 GGUF（`general.architecture=qwen35`）；
`--hf-checkpoint` 是含 `config.json` 与 `model*.safetensors` 的 HF 目录，
其中 `score.weight` 形状为 `[num_labels, hidden_size]`（BF16）。转换器原样复制
骨干张量，只追加 `cls.output.weight` / `cls.output.bias` 两个张量，并写入
`qwen35.pooling_type`、`qwen35.classifier.label_strings`、
`qwen35.classifier.nli_template` 等 metadata。

## 2. 跑冒烟样例

```bash
cargo run --release --example test_openjev_nli -- \
  "$OUT_DIR/openjev-qwen35-0.8b.gguf"
```

该 example 加载转换后的 GGUF，按 config 里的 `nli_template` 编码四组
`(premise, hypothesis)`，做完整 causal prefill，取最后一个非 pad token 的
RMSNorm 后 hidden state 过分类头，softmax 后打印各类概率与 argmax。

## 3. 已知限制

### What does NOT work today

`Qwen3.5Model::forward` carries significant numerical drift even at
modest depth — the shipped `tests/qwen35_reference.rs` budgets
`result_output abs_tol=0.5` (last-layer output) and
`attn_norm-63 abs_tol=1.25` (last-layer pre-norm). That's tolerable for
generation / argmax-only scoring (the `qwen3.5` row in MODEL_LIST.md uses
it for text + image multimodal decode) but too large for NLI-style
classification where the argmax depends on small logit differences and
absolute scale. Concretely, running the four samples above we get:

| sample | oracle argmax | Rust argmax | agreement? |
| --- | --- | --- | --- |
| 0 — "bird below" vs "bird 0.05 below" | neutral (96%) | neutral (75%) | ✓ |
| 1 — "man playing guitar" vs "someone making music" | entailment (98%) | neutral (96%) | ✗ |
| 2 — "no dog" vs "there is a dog" | contradiction (99%) | neutral (86%) | ✗ |
| 3 — "cat on mat" vs "sky is blue" | neutral (98%) | entailment (58%) | ✗ |

So: the conversion + classifier plumbing is end-to-end correct (no
crashes, the right tensors are loaded, the post-prefill RMSNorm runs,
the score matmul executes with the expected dimensions and dtype, softmax
is taken from the logits the model actually produces). The numeric
output of `Qwen35Model::forward` itself is far enough from a HF
reference that the resulting classifier head argmax is wrong for
75 % of the smoke-test pairs.

The drift is concentrated in the delta-rule linear-attention path (the
`Qcur-3`, `Kcur-3`, `layer_output-3`, etc. tolerances are all `0.075` to
`1.5`); the partial rotational RoPE scheme (25 % rotary) is also known
to drift. Both are pre-existing qwen35 forward limitations that the
reference test already documents — they are not introduced by this
work.

If `Qwen3.5Model::forward` were ever brought closer to HF numerics,
this entry would light up automatically: rerun `cargo run --release
--example test_openjev_nli` and the argmaxes should flip to
`[neutral, entailment, contradiction, neutral]` for the four samples
above. Until then, the right path for 3-class NLI on Qwen3.5 in this
engine is either:

* treat the drift as a calibration problem (per-layer scale + bias
  correction trained on a small labelled set), or
* use the qwen3 rerank path for binary NLI-style tasks where the drift
  is below the threshold for an argmax flip (the abs_tol on
  `Qwen3Model::forward` is `1e-4` instead of `0.5`).