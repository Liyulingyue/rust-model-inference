# Inkling 2 DSpark 转换器

把 Inkling 2 发布的 DSpark 投机草稿 `mtp.safetensors` 转成上游 llama.cpp
同布局的 `dflash` GGUF，仓库的 DSpark loader 与
`llama-server --spec-type draft-dspark` 读同一个文件。

```bash
python3 tools/converter/inkling2_dspark/convert_inkling2_dspark.py \
  --mtp models/Inkling-2-Mini-Fast-GGUF/mtp.safetensors \
  --target models/Inkling-2-Mini-Fast-GGUF/LuceLoop-26B-Fast-IQ4_NL.gguf \
  --config /path/to/config.json \
  --out models/Inkling-2-Mini-Fast-GGUF/LuceLoop-26B-Fast-DSpark.gguf
```

`--config` 是原始 checkpoint 的 `config.json`，转换器只读它的 `mtp_config`
块（`target_layer_ids`、`block_size`、`markov_head_type`、层宽等）。

## 输入

| 文件 | 取用 |
| --- | --- |
| `mtp.safetensors` | 三层 draft 的注意力/MLP 权重与 norm、markov 头、`fuse_weight`、`mask_embed` |
| 目标 GGUF | `output.weight`（unembed）、`token_embd_norm.weight`、tokenizer |
| `config.json` | `mtp_config` |

## 输出

* `dflash.*` metadata：`block_count`、`target_layers`、`block_size`、
  `sample_from_anchor=false`、`has_confidence_head=false`、
  `has_markov_context=true`、滑窗 `1025` 与 pattern `[1,0,1]`。
* 张量：`blk.{i}.attn_{q,k,v,output}`、`blk.{i}.attn_{k,v}_ctx`、
  `blk.{i}.attn_k_ctx_norm`、`blk.{i}.ctx_mix`、`blk.{i}.ctx_norm`、
  `blk.{i}.ffn_{gate,up,down}`、`markov_w1`、`markov_w2`(+bias)、
  `joint_proj`(+bias)、`markov_ctx_mix`、`markov_ctx_norm`、`mask_embd`、
  `output_norm`、`token_embd_norm`。

  草稿不带 `d2t`：它用目标模型的 output head 出草稿 logits，markov 头
  直接在这份已补齐词表的 logits 上逐行相加。

## 与上游的差异

上游 llama.cpp 的 `conversion/inkling2.py::Inkling2DSparkModel` 用原始
checkpoint 的 **float32** unembed 折叠 `markov_w2 = unembed @ hidden_out`；
本转换器用目标 GGUF 里的 unembed（`IQ4_NL` 档是 Q8_0），因此草稿 logits
的末位与上游不同。草稿只提议 token、由目标验证，投机输出不变。

上游的 `markov_w2.bias` 也是折叠出来的（`unembed @ hidden_out.bias`），
本转换器照此实现。
