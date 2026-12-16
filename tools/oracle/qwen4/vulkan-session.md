# Qwen4 实验性 Vulkan session：final HC + 词表投影

## 范围

设置 `RMI_QWEN4_VULKAN_HC=1` 并指定 `--compute auto` 后，满足设备条件时，Vulkan 只重算
需要 logits 的最后一行 final HC（归一化、门控与混合）并完成该行的词表投影。CPU 仍计算并保留
全部混合隐藏行，负责主干、PLE、QSA、GDN、KV 和会话状态。此路径不支持整模 offload 或严格
`--compute vulkan`；本文不做性能、吞吐或加速比声明。未设置开关时，默认行为不变。

| Qwen4-35B-A3B 文本复现目标 | Final HC 下/上投影 | 词表投影 |
| --- | --- | --- |
| UD-Q4_K_S GGUF（传首片，两片同目录） | Q8_0 | Q6_K |
| 官方 FP8 转换的 Q8_0 GGUF | Q8_0 | Q8_0 |

设备须支持直接映射的 arena 和相应的量化 activation 路径。无可用设备、不支持的权重或 HC
执行失败时，Auto 回退到 CPU。`RMI_COMPUTE_TRACE=1` 下，只有
`compute requested=Auto scope=qwen4.output_hc backend=Vulkan rows=1` 表示接受了设备 HC 输出；
Vulkan 初始化日志不算。旧 `RMI_QWEN4_VULKAN_HEAD=1` 仅对 CPU 混合行做词表投影，使用
`scope=qwen4.output`；普通 session 两个开关都开时优先 HC。

**MTP：** 进入 MTP prefill 前禁用设备 HC。只开 HC 时走 CPU；HC 和 HEAD 都开时保留原先可用的
HEAD 路径，只对最后一行做设备词表投影；HEAD 不可用时仍走 CPU；该选择保留到此会话结束（包括 reset）。MTP draft、中间验证行和状态始终在 CPU。

## 复现

从仓库根目录使用当前版本、带 `vulkan,parity-trace` features 的现成 CLI 和 server。每种权重串行
比较；先选一个 `MODEL` 跑 CLI，再换另一种。也可把提示换成 `你好，请介绍一下你自己。` 重复同组对照。

```bash
CLI=/path/to/rust-model-inference
SERVER=/path/to/rust-model-server
MODEL=/path/to/model.gguf
OUT=$(mktemp -d /tmp/qwen4-vulkan-session.XXXXXXXX)
unset RMI_QWEN4_VULKAN_HC RMI_QWEN4_VULKAN_HEAD RMI_SCALAR RMI_F32_ACTIVATIONS RUST_QWEN35_DEBUG_LOGITS
COMMON=(--model "$MODEL" --threads 8 --kv-cache f32 --max-context 64 --prefill-batch-size 32)
run_cli() {
  local label=$1 mode=$2; shift 2
  RMI_COMPUTE_TRACE=1 RMI_PARITY_TRACE="$OUT/$label.jsonl" \
    RMI_PARITY_FILTER=qwen4.output_logits,qwen35.greedy_token_ids \
    "$CLI" "${COMMON[@]}" --compute "$mode" --prompt 'Hello' --max-tokens 6 --temp 0 "$@" \
    >"$OUT/$label.stdout" 2>"$OUT/$label.stderr"
}
run_cli cpu cpu
RMI_QWEN4_VULKAN_HC=1 run_cli hc auto
# 有 MTP 的权重：只开 HC 应无设备行；双开关在设备可用时应只有旧 HEAD 设备行。
RMI_QWEN4_VULKAN_HC=1 run_cli mtp-hc auto --mtp-draft 3
RMI_QWEN4_VULKAN_HC=1 RMI_QWEN4_VULKAN_HEAD=1 run_cli mtp-both auto --mtp-draft 3
```

CLI 和 HTTP（`/v1/chat/completions` 的 JSON 和 SSE）使用同一份[验收脚本](compare_vulkan_session.py)。
先把 `Q4`、`Q8` 设为上表两种权重的本地路径：

```bash
python3 tools/oracle/qwen4/compare_vulkan_session.py --cli "$CLI" --server "$SERVER" --q4 "$Q4" --q8 "$Q8"
python3 tools/oracle/qwen4/compare_vulkan_session.py --cli "$CLI" --server "$SERVER" --q4 "$Q4" --q8 "$Q8" --mode fallback --format q4 --prompt en --tokens 2
```

以同权重、同提示的 CPU 为对照，匹配 prefill 和逐步 decode 的 `qwen4.output_logits` 全词表
（每行 248,320 项），要求 greedy ID 一致、最大绝对误差 ≤ 0.05、相对 RMSE ≤ 0.003。
设备用例每个 logits 行应有一条 HC Vulkan trace；无 ICD 用例应有明确的无设备诊断且无 Vulkan 行，
不能算作设备验收。该脚本不检查 MTP；上面的 MTP 命令只验证设备路径选择。
[compare_device.py](compare_device.py) 只验证旧 HEAD，运行它时不要设置 HC。

## 实测

Apple M3 Max / MoltenVK 1.4.2，F32 KV，英文 'Hello' 和中文自我介绍，各生成 6 个 token。
每个模型分别比较 CLI、HTTP JSON 和 HTTP SSE 共 36 行，每行 248,320 个 logits；
每个设备输出行均有实际 HC Vulkan trace。两套模型的 greedy ID 全一致。

| 权重 | 全词表对照 | 最大绝对误差 | 最大相对 RMSE |
| --- | ---: | ---: | ---: |
| UD-Q4_K_S / Q6_K head | 36 行 | 1.91e-6 | 6.87e-8 |
| 官方 FP8→Q8_0 / Q8_0 head | 36 行 | 0（观测） | 0（观测） |

强制使用不存在的 ICD：UD-Q4_K_S 的 CLI、HTTP JSON 和 SSE 各 2 行无 Vulkan dispatch，
与 CPU 的 token 和全词表 logits 均一致。这是回退验证，不计为设备用例。

- 两套权重另测 6 个中文 greedy MTP token。仅 HC 开关没有设备输出；双开关只接受旧 HEAD 的 4 / 3 行设备输出（Q4 / Q8）。对照 CPU 的 9 / 7 行 target/verify 全词表 logits 均观察到误差 0。
- UD-Q4_K_S + F16 mmproj 的 HTTP 加权 grouped-image JEV 触发 3 行 HC，CPU 和 Auto 同选 Red/A，`score=0.9999886751174927`，概率与评分字段差异为 0。
- 会话故障注入实际提交一次后报告 fence timeout，未读取 logits，当前和后续行均由 CPU 正确生成。完整 CPU 隐藏行不变，PLE 历史仅提交一次；已禁用的 adapter 在 reset 后也不重试。严格 Vulkan 在两开关都开启时仍明确拒绝整模。
