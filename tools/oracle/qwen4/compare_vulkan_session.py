#!/usr/bin/env python3
"""Serial Qwen4 final HC + head acceptance with already-built CLI/server binaries."""
import argparse
import array
import contextlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
Q4 = ROOT / 'models/Qwen4-35B-A3B-GGUF/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf'
Q8 = ROOT / 'models/Qwen4-35B-A3B-FP8/qwen4-35b-a3b-fp8-q8_0.gguf'
PROMPTS = {'en': 'Hello', 'zh': '你好，请介绍一下你自己。'}
VOCAB = 248_320
LOGITS, IDS = 'qwen4.output_logits', 'qwen35.greedy_token_ids'
HC, HEAD = 'qwen4.output_hc', 'qwen4.output'
ABS, REL = 0.05, 0.003
TRACE = re.compile(r'^compute requested=(\w+) scope=(qwen4\S+) backend=(\w+) rows=(\d+)\s*$', re.M)
NO_DEVICE = re.compile(r'Unable to find a Vulkan driver|VK_ERROR_INCOMPATIBLE_DRIVER|'
                       r'ERROR_INCOMPATIBLE_DRIVER|no (?:usable |compatible |hardware )?(?:Vulkan |physical )?(?:compute )?devices?\b|'
                       r'no (?:Vulkan )?ICDs?\b', re.I)
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def environment(mode, trace):
    env = os.environ.copy()
    for k in ('RMI_QWEN4_VULKAN_HC', 'RMI_QWEN4_VULKAN_HEAD', 'RMI_F32_ACTIVATIONS',
              'RMI_SCALAR', 'RUST_QWEN35_DEBUG_LOGITS'):
        env.pop(k, None)
    env.update(RMI_COMPUTE_TRACE='1', RMI_PARITY_TRACE=str(trace),
               RMI_PARITY_FILTER=LOGITS + ',' + IDS, TMPDIR=str(trace.parent))
    if mode != 'cpu':
        env['RMI_QWEN4_VULKAN_HC'] = '1'
    if mode == 'fallback':
        missing = str(trace.parent / 'intentionally-nonexistent-vulkan-icd.json')
        require(not Path(missing).exists(), 'fallback ICD path unexpectedly exists')
        env.update(VK_DRIVER_FILES=missing, VK_ICD_FILENAMES=missing)
        env.pop('VK_ADD_DRIVER_FILES', None)
    return env


def proc_args(args, model, mode):
    return ['--model', str(model), '--compute', 'cpu' if mode == 'cpu' else 'auto',
            '--threads', str(args.threads), '--kv-cache', 'f32',
            '--max-context', '64', '--prefill-batch-size', '32']


def spawn(cmd, env, stdout, stderr, cwd):
    print('+', shlex.join(cmd), flush=True)
    return subprocess.Popen(cmd, env=env, cwd=cwd, stdin=subprocess.DEVNULL,
                            stdout=stdout, stderr=stderr, start_new_session=True)


def stop(proc):
    if proc.poll() is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)


def read_log(path):
    return path.read_text(encoding='utf-8', errors='replace')


def read_trace(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def read_rows(records, where):
    rows = [r for r in records if r.get('name') == LOGITS]
    require(rows, f'{where}: no full logits; check --features parity-trace and checkpoint on the selected branch')
    first = rows[0].get('step')
    require(type(first) is int and first >= 0, f'{where}: bad first logit step')
    result = []
    for i, r in enumerate(rows):
        require(r.get('shape') == [1, VOCAB] and r.get('len') == VOCAB
                and r.get('finite') is True and r.get('step') == first + i,
                f'{where}: missing/nonfinite/misordered full-vocab row {i}')
        data = array.array('f')
        raw = Path(r['binary_path']).read_bytes()
        require(len(raw) == 4 * VOCAB and data.itemsize == 4, f'{where}: truncated F32 sidecar at step {r["step"]}')
        data.frombytes(raw)
        if sys.byteorder != 'little':
            data.byteswap()
        require(all(map(math.isfinite, data)), f'{where}: non-finite values in sidecar at step {r["step"]}')
        result.append((r['step'], data))
    return result


def argmax(data):
    # std::iter::Iterator::max_by used for the CLI returns the last tie.
    return max(range(len(data) - 1, -1, -1), key=data.__getitem__)


def compare_rows(reference, candidate, where):
    require([p for p, _ in reference] == [p for p, _ in candidate], f'{where}: logit step/count mismatch')
    metrics = []
    for (step, cpu), (_, test) in zip(reference, candidate):
        max_abs = max(abs(a - b) for a, b in zip(cpu, test))
        err = math.fsum((a - b) ** 2 for a, b in zip(cpu, test))
        denom = math.fsum(a * a for a in cpu)
        rel = math.sqrt(err / denom) if denom else (0.0 if not err else math.inf)
        ref_id, got_id = argmax(cpu), argmax(test)
        require(ref_id == got_id and max_abs <= ABS and rel <= REL,
                f'{where}: step {step}, greedy {ref_id} vs {got_id}, max_abs={max_abs:.8g}, rel_rmse={rel:.8g}; '
                'not comparing subsequent potentially divergent prefixes')
        metrics.append(dict(step=step, greedy_id=ref_id, max_abs=max_abs, rel_rmse=rel))
    return metrics


def check_backend(log, mode, n, where, startup=''):
    events = TRACE.findall(log)
    hc = [e for e in events if e[1] == HC and e[2] == 'Vulkan']
    old = [e for e in events if e[1] == HEAD and e[2] == 'Vulkan']
    require(not old, f'{where}: old head-only Vulkan path accepted {len(old)} rows')
    if mode == 'device':
        require(hc == [('Auto', HC, 'Vulkan', '1')] * n,
                f'{where}: {len(hc)}/{n} accepted Vulkan HC rows (strict scope {HC}, requested=Auto, rows=1)')
    else:
        require(not hc, f'{where}: unexpected Vulkan HC on {mode}')
    if mode == 'fallback':
        joined = startup + '\n' + log
        require('[GPU] Vulkan device:' not in joined and NO_DEVICE.search(joined),
                f'{where}: no explicit no-device/driver diagnosis (or a device still initialized); not fallback proof')
    # Diagnostic only: the strict gate is one accepted HC scope line per logits row.
    counters = [int(x) for x in re.findall(r'compute counters=device_cumulative .*?\bsubmissions: (\d+)', log)]
    return dict(accepted_hc=len(hc), cumulative_submissions=counters)


def cli(args, base, model, mode, prompt):
    trace, err = base.with_suffix('.jsonl'), base.with_suffix('.stderr.log')
    out = base.with_suffix('.stdout.log')
    cmd = [str(args.cli), *proc_args(args, model, mode), '--prompt', prompt,
           '--max-tokens', str(args.tokens), '--temp', '0']
    start = time.monotonic()
    with out.open('wb') as stdout, err.open('wb') as stderr:
        proc = spawn(cmd, environment(mode, trace), stdout, stderr, base.parent)
        try:
            rc = proc.wait(timeout=args.timeout)
            require(rc == 0, f'CLI {mode} exited {rc}: {err}')
        finally:
            stop(proc)
    log = read_log(err)
    pats = re.findall(r'\[RUST_TOKENS\] n=(\d+) ids=(\[[^\n]+\])', log)
    require(len(pats) == 1, f'{err}: expected one prompt token ID trace')
    prompt_ids = json.loads(pats[0][1])
    require(len(prompt_ids) == int(pats[0][0]) > 0, f'{err}: prompt ID count mismatch')
    records = read_trace(trace)
    rows = read_rows(records, trace)
    ids = [r.get('token_ids') for r in records if r.get('name') == IDS]
    require(ids == [[argmax(data) for _, data in rows]], f'{trace}: CLI actual greedy IDs differ from full-row argmax; or IDs missing')
    require(2 <= len(ids[0]) <= args.tokens and rows[0][0] == len(prompt_ids) - 1,
            f'{trace}: expected prefill and at least one decode row at the budget/positions')
    evidence = check_backend(log, mode, len(rows), err)
    return dict(prompt_ids=prompt_ids, sampled_ids=ids[0], wall_s=time.monotonic() - start, **evidence), rows


def parse_chat(raw, stream):
    if not stream:
        d = json.loads(raw)
        c, = d['choices']
        require('error' not in d and c['message']['role'] == 'assistant', 'invalid JSON chat response')
        return c['message']['content'], c['finish_reason'], d['usage']
    # The server writes blank-line-separated SSE data events, with optional comments.
    content, reasons, usages, done = [], [], [], False
    for frame in raw.replace('\r\n', '\n').split('\n\n'):
        data = '\n'.join(l[5:].lstrip(' ') for l in frame.splitlines() if l.startswith('data:'))
        if not data:
            continue
        require(not done, 'SSE data after [DONE]')
        if data == '[DONE]':
            done = True
            continue
        d = json.loads(data)
        require('error' not in d and d.get('object') == 'chat.completion.chunk', f'SSE error or unexpected event: {d}')
        if d.get('usage') is not None:
            usages.append(d['usage'])
        for choice in d['choices']:
            require(choice['index'] == 0, 'unexpected SSE choice index')
            content.append(choice['delta'].get('content') or '')
            if choice.get('finish_reason') is not None:
                reasons.append(choice['finish_reason'])
    require(done and len(reasons) == len(usages) == 1, 'SSE missing/duplicate usage, finish, or [DONE]')
    return ''.join(content), reasons[0], usages[0]


def http_one(args, url, trace, log, startup, model, mode, case, stream):
    label = case + ('-sse' if stream else '-json')
    before, prior_log = len(read_trace(trace)), log.stat().st_size
    body = dict(model=model.stem, messages=[dict(role='user', content=PROMPTS[case])],
                temperature=0, max_tokens=args.tokens, stream=stream)
    if stream:
        body['stream_options'] = dict(include_usage=True)
    out = trace.parent / (label + ('.sse' if stream else '.json'))
    body_path, headers = trace.parent / (label + '.request.json'), trace.parent / (label + '.headers')
    dump(body_path, body)
    start = time.monotonic()
    subprocess.run(['curl', '--disable', '--noproxy', '*', '--silent', '--show-error', '--fail-with-body',
                    '--no-buffer', '--connect-timeout', '3', '--max-time', str(args.timeout),
                    '-H', 'Content-Type: application/json', '--data-binary', '@' + str(body_path),
                    '-D', str(headers), '-o', str(out), url + '/v1/chat/completions'],
                   cwd=trace.parent, timeout=args.timeout + 5, check=True)
    mime = 'text/event-stream' if stream else 'application/json'
    require(re.search(r'^content-type:\s*' + re.escape(mime) + r'(?:;|\s*$)', read_log(headers), re.I | re.M),
            f'{out}: unexpected response content type')
    text, reason, usage = parse_chat(read_log(out), stream)
    require(isinstance(text, str) and text and reason in ('length', 'stop'), f'{out}: invalid text/finish: {reason}')
    n, generated = usage['prompt_tokens'], usage['completion_tokens']
    require(type(n) is int and 0 < n <= 32 and type(generated) is int and 1 <= generated <= args.tokens
            and usage['total_tokens'] == n + generated and (reason != 'length' or generated == args.tokens),
            f'{out}: invalid usage: {usage}')
    rows = read_rows(read_trace(trace)[before:], out)
    upper = generated if reason == 'length' else min(args.tokens, generated + 1)
    require(rows[0][0] == n - 1 and max(2, generated) <= len(rows) <= upper,
            f'{out}: expected prefill + decode and complete HTTP checkpoints (step {rows[0][0]}, rows {len(rows)}, usage {usage})')
    with log.open('rb') as file:
        file.seek(prior_log)
        tail = file.read().decode('utf-8', errors='replace')
    evidence = check_backend(tail, mode, len(rows), out, startup)
    return dict(text=text, finish=reason, usage=usage, wall_s=time.monotonic() - start, **evidence), rows


def server(args, directory, model, mode, cases):
    directory.mkdir()
    trace, log = directory / 'parity.jsonl', directory / 'server.log'
    # Request a free loopback port; never adopt an unrelated pre-existing server.
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    url = f'http://127.0.0.1:{port}'
    cmd = [str(args.server), *proc_args(args, model, mode), '--host', '127.0.0.1', '--port', str(port)]
    with log.open('wb') as output:
        proc = spawn(cmd, environment(mode, trace), output, subprocess.STDOUT, directory)
        try:
            deadline = time.monotonic() + args.timeout
            while time.monotonic() < deadline:
                require(proc.poll() is None, f'server exited {proc.returncode}: {log}')
                startup = read_log(log)
                if 'Server listening on ' + url in startup:
                    try:
                        with HTTP.open(url + '/health', timeout=1) as response:
                            if response.status == 200:
                                break
                    except OSError:
                        pass
                time.sleep(.25)
            else:
                raise TimeoutError(f'server did not become ready: {log}')
            return {(case, streamed): http_one(args, url, trace, log, startup, model, mode, case, streamed)
                    for case in cases for streamed in (False, True) if mode != 'cpu' or not streamed}
        finally:
            stop(proc)


def validate_inputs(args, formats):
    for executable in [args.cli, *([] if args.cli_only else [args.server])]:
        require(executable.is_file() and os.access(executable, os.X_OK), f'not executable: {executable}')
    for label in formats:
        model = getattr(args, label)
        if label == 'q4':
            require(model.name.endswith('-00001-of-00002.gguf'), 'pass the first of the two real UD-Q4_K_S shards')
            shard2 = model.with_name(model.name.replace('-00001-of-00002.gguf', '-00002-of-00002.gguf'))
            inventory = [(model, 22655508576), (shard2, 11520258240)]
        else:
            inventory = [(model, 59979779872)]
        for path, expected_bytes in inventory:
            require(path.is_file() and path.stat().st_size == expected_bytes,
                    f'missing or unexpected model size (expected {expected_bytes} B): {path}')


def signal_exit(signum, frame):
    raise KeyboardInterrupt(f'signal {signum}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cli', type=Path, required=True, help='new rust-model-inference with vulkan,parity-trace')
    p.add_argument('--server', type=Path, help='new rust-model-server with vulkan,parity-trace (defaults to CLI sibling)')
    p.add_argument('--q4', type=Path, default=Q4)
    p.add_argument('--q8', type=Path, default=Q8)
    p.add_argument('--format', choices=['both', 'q4', 'q8'], default='both')
    p.add_argument('--prompt', choices=['both', *PROMPTS], default='both')
    p.add_argument('--mode', choices=['device', 'fallback'], default='device',
                   help='explicitly request no-ICD CPU fallback instead of validating GPU')
    p.add_argument('--cli-only', action='store_true', help='skip HTTP; full matrix by default')
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--tokens', type=int, default=6)
    p.add_argument('--timeout', type=int, default=600, help='seconds per CLI process, HTTP startup, or HTTP request')
    args = p.parse_args()
    if not (1 <= args.threads and 2 <= args.tokens <= 16 and args.timeout > 0):
        p.error('need threads >=1, tokens between 2 and 16, and timeout >0')
    args.cli = args.cli.resolve()
    args.server = (args.server or args.cli.with_name('rust-model-server')).resolve()
    args.q4, args.q8 = args.q4.resolve(), args.q8.resolve()
    formats = ['q4', 'q8'] if args.format == 'both' else [args.format]
    cases = list(PROMPTS) if args.prompt == 'both' else [args.prompt]
    signal.signal(signal.SIGTERM, signal_exit)
    run = None
    try:
        validate_inputs(args, formats)
        run = Path(tempfile.mkdtemp(prefix='qwen4-vulkan-session-')).resolve()
        print('ARTIFACTS:', run, flush=True)
        dump(run / 'run.json', {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
        for label in formats:
            model = getattr(args, label)
            directory = run / label
            directory.mkdir()
            for case in cases:
                print(f'{label} CLI {case}', flush=True)
                cpu, cr = cli(args, directory / f'{case}-cpu', model, 'cpu', PROMPTS[case])
                cand, ar = cli(args, directory / f'{case}-{args.mode}', model, args.mode, PROMPTS[case])
                require(cpu['prompt_ids'] == cand['prompt_ids'], f'{label}/{case}: CLI prompt IDs differ')
                metrics = compare_rows(cr, ar, f'{label}/{case} CLI')
                require(cpu['sampled_ids'] == cand['sampled_ids'], f'{label}/{case}: actual sampled ID mismatch')
                dump(directory / f'{case}-cli-result.json', dict(cpu=cpu, candidate=cand, rows=metrics))
                print(f'  PASS {len(metrics)} CLI rows, ids={cpu["sampled_ids"]}', flush=True)
            if not args.cli_only:
                print(f'{label} HTTP CPU JSON then {args.mode} JSON/SSE', flush=True)
                cp = server(args, directory / 'http-cpu', model, 'cpu', cases)
                ap = server(args, directory / ('http-' + args.mode), model, args.mode, cases)
                for case in cases:
                    oracle, rows = cp[case, False]
                    for streamed in (False, True):
                        wire = 'sse' if streamed else 'json'
                        result, candidate = ap[case, streamed]
                        where = f'{label}/{case} HTTP {wire}'
                        require(all(result[k] == oracle[k] for k in ('text', 'usage', 'finish')), f'{where}: text/usage/finish differs from CPU JSON')
                        metrics = compare_rows(rows, candidate, where)
                        dump(directory / f'{case}-http-{wire}-result.json', dict(cpu=oracle, candidate=result, rows=metrics))
                        print(f'  PASS {where} ({len(metrics)} full rows)', flush=True)
        print('PASS:', 'verified no-device CPU fallback; GPU not tested' if args.mode == 'fallback'
              else 'verified Auto Vulkan final HC + head and CPU parity', flush=True)
        return 0
    except (OSError, ValueError, KeyError, TypeError, TimeoutError, subprocess.SubprocessError, KeyboardInterrupt) as e:
        print(f'FAIL: {e}' + (f' (artifacts: {run})' if run else ''), file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
