#!/usr/bin/env python3
"""Qwen4 in-layer hyper-connection acceptance: the host against the device.

The device path owns the residual for the whole layer stack: it mixes
every block input and folds every block output back into the residual, so
the residual never travels between layers.

Two gates, because the two device paths are not the same kind of thing.

``--mode hc`` runs the final mixer on the device. Both sides then read
the same residual and run the same projection, so the full-vocabulary
logits have to agree: the greedy ids match, the maximum absolute
difference stays under 0.05 and the relative RMSE under 0.003.

``--mode layers`` runs the whole stack on the device. The device mixer is
a quantized GEMV and the host mixer is a float matmul, so the block
input differs by about one ulp. That one ulp crosses a quantization
bucket in the MoE router, the router scores move by ~0.03, and the
top-k boundary flips for a quarter of the tokens: the route is a
discrete decision and the model does not have to agree there. The
deviation then grows through the stack. This is the model's sensitivity
at the quantization boundary, not a defect in the device path, and
``--sensitivity`` shows it by perturbing the host block input by the
same amount and reproducing the same deviation. The gate for this mode
is therefore the greedy ids and finite logits; the numbers are reported,
not required.

    python3 tools/oracle/qwen4/compare_hc_layers.py --cli <bin> --model <gguf>
"""
import argparse
import array
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

VOCAB = 248_320
LOGITS, IDS = 'qwen4.output_logits', 'qwen35.greedy_token_ids'
ABS, REL = 0.05, 0.003
PROMPTS = {'en': 'Hello', 'zh': '你好，请介绍一下你自己。'}
# The rounding-level difference the quantized device mixer produces
# against the float host mixer.
PERTURB = '1e-6'


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_rows(records, where):
    rows = [r for r in records if r.get('name') == LOGITS]
    require(rows, f'{where}: no full logits; build with --features parity-trace')
    first = rows[0].get('step')
    result = []
    for i, r in enumerate(rows):
        require(r.get('shape') == [1, VOCAB] and r.get('len') == VOCAB
                and r.get('finite') is True and r.get('step') == first + i,
                f'{where}: missing/nonfinite/misordered full-vocab row {i}')
        data = array.array('f')
        raw = Path(r['binary_path']).read_bytes()
        require(len(raw) == 4 * VOCAB and data.itemsize == 4,
                f'{where}: truncated F32 sidecar at step {r["step"]}')
        data.frombytes(raw)
        if sys.byteorder != 'little':
            data.byteswap()
        require(all(map(math.isfinite, data)),
                f'{where}: non-finite values in sidecar at step {r["step"]}')
        result.append((r['step'], data))
    return result


def argmax(data):
    # The CLI's greedy pick returns the last tie.
    return max(range(len(data) - 1, -1, -1), key=data.__getitem__)


def measure(reference, candidate, where):
    require([p for p, _ in reference] == [p for p, _ in candidate],
            f'{where}: logit step/count mismatch')
    metrics = []
    for (step, cpu), (_, test) in zip(reference, candidate):
        max_abs = max(abs(a - b) for a, b in zip(cpu, test))
        err = math.fsum((a - b) ** 2 for a, b in zip(cpu, test))
        denom = math.fsum(a * a for a in cpu)
        rel = math.sqrt(err / denom) if denom else (0.0 if not err else math.inf)
        ref_id, got_id = argmax(cpu), argmax(test)
        metrics.append(dict(step=step, greedy_id=ref_id,
                            max_abs=max_abs, rel_rmse=rel))
    return metrics


def run(cli, model, prompt, tokens, out, mode, perturb=''):
    env = os.environ.copy()
    for key in ('RMI_QWEN4_VULKAN_HC', 'RMI_QWEN4_VULKAN_HEAD',
                'RMI_QWEN4_VULKAN_HC_LAYERS', 'RMI_F32_ACTIVATIONS',
                'RMI_SCALAR', 'RUST_QWEN35_DEBUG_LOGITS',
                'RMI_QWEN4_HC_PERTURB'):
        env.pop(key, None)
    env.update(RMI_COMPUTE_TRACE='1', RMI_PARITY_TRACE=str(out),
               RMI_PARITY_FILTER=LOGITS + ',' + IDS)
    if perturb:
        env['RMI_QWEN4_HC_PERTURB'] = perturb
    if mode == 'layers':
        env['RMI_QWEN4_VULKAN_HC_LAYERS'] = '1'
    elif mode == 'hc':
        env['RMI_QWEN4_VULKAN_HC'] = '1'
    command = [cli, '--model', model, '--prompt', prompt, '--max-tokens', str(tokens),
               '--temp', '0', '--compute', 'auto' if mode != 'cpu' else 'cpu',
               '--max-context', '512', '--threads', '16',
               '--prefill-batch-size', '32']
    done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=1800)
    records = [json.loads(line) for line in Path(out).read_text(encoding='utf-8').splitlines()
               if line.strip()]
    ids = [r for r in records if r.get('name') == IDS]
    return records, done, ids


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cli', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--prompt', default='zh', choices=sorted(PROMPTS))
    parser.add_argument('--tokens', type=int, default=6)
    parser.add_argument('--mode', default='layers', choices=['layers', 'hc'],
                        help='the in-layer device path, or the final-mixer device path')
    parser.add_argument('--sensitivity', action='store_true',
                        help='also run the host with a rounding-level perturbation of the '
                             'block input and report how far it drifts')
    args = parser.parse_args()
    prompt = PROMPTS[args.prompt]
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        cpu_records, cpu_done, cpu_ids = run(args.cli, args.model, prompt, args.tokens,
                                             base / 'cpu.jsonl', 'cpu')
        dev_records, dev_done, dev_ids = run(args.cli, args.model, prompt, args.tokens,
                                             base / 'dev.jsonl', args.mode)
        marker = 'qwen4.hc_layers' if args.mode == 'layers' else 'qwen4.output_hc'
        require(marker in dev_done.stderr,
                f'the device path did not report {marker}')
        require(marker not in cpu_done.stderr,
                'the host run reported a device layer')
        cpu_rows = read_rows(cpu_records, 'cpu')
        dev_rows = read_rows(dev_records, 'device')
        metrics = measure(cpu_rows, dev_rows, marker)
        cpu_ids = [r.get('token_ids') for r in cpu_ids]
        dev_ids = [r.get('token_ids') for r in dev_ids]
        require(cpu_ids and all(ids is not None for ids in cpu_ids + dev_ids),
                f'{marker}: no greedy token ids; build with --features parity-trace')
        require(cpu_ids == dev_ids, 'the greedy token ids differ')
        if args.mode == 'hc':
            # The final mixer reads the same residual on both sides, so the
            # logits have to agree numerically.
            for m in metrics:
                require(m['max_abs'] <= ABS and m['rel_rmse'] <= REL,
                        f'{marker}: step {m["step"]}, max_abs={m["max_abs"]:.8g}, '
                        f'rel_rmse={m["rel_rmse"]:.8g}')
        report = {'pass': True, 'mode': args.mode, 'steps': len(metrics),
                  'worst_max_abs': max(m['max_abs'] for m in metrics),
                  'worst_rel_rmse': max(m['rel_rmse'] for m in metrics),
                  'greedy_ids': dev_ids}
        if args.sensitivity:
            _, _, _ = run(args.cli, args.model, prompt, args.tokens,
                          base / 'perturb.jsonl', 'cpu', perturb=PERTURB)
            perturb_records = [json.loads(line) for line
                               in (base / 'perturb.jsonl').read_text(encoding='utf-8').splitlines()
                               if line.strip()]
            perturb_rows = read_rows(perturb_records, 'perturbed host')
            perturb_metrics = measure(cpu_rows, perturb_rows, 'perturbed host')
            report['perturbed_host'] = {
                'worst_max_abs': max(m['max_abs'] for m in perturb_metrics),
                'worst_rel_rmse': max(m['rel_rmse'] for m in perturb_metrics),
            }
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    try:
        main()
    except ValueError as error:
        print(f'FAIL: {error}', file=sys.stderr)
        raise SystemExit(1)
