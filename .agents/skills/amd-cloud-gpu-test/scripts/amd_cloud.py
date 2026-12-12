#!/usr/bin/env python3
"""amd_cloud —— AMD Radeon Cloud 远程测试助手（paramiko 版）。

为什么有这个东西：Windows 本机用裸 `ssh`/`scp` 拼命令行会踩一堆坑
（Win32-OpenSSH 与 MSYS2 OpenSSH 行为不一致、PowerShell 引号与 `$LASTEXITCODE`
不可靠、GB 级 scp 静默截断且无法续传、SSH wrapper 超时导致进程被砍）。
本脚本把这些收敛成结构化子命令，Windows / Linux / 麒麟上行为一致。

用法速查（alias 默认 radeon-cloud，可用 -a/--alias 覆盖）：

    python amd_cloud.py config                  # 打印解析出的连接参数（不连网）
    python amd_cloud.py doctor                 # 自检：paramiko / ssh config / 身份密钥 / TCP 可达
    python amd_cloud.py exec "rocm-smi"        # 跑一条命令，实时回显，退出码透传
    python amd_cloud.py exec --file build.sh   # 把本地脚本喂给远端 bash -s
    python amd_cloud.py bg build -- "cargo build --release"   # 后台跑，落 log/pid/rc
    python amd_cloud.py status build           # 看后台任务状态（rc / pid 存活）
    python amd_cloud.py log build --tail 50    # 看日志
    python amd_cloud.py wait build --timeout 1800
    python amd_cloud.py push local.gguf /root/local.gguf [--resume]
    python amd_cloud.py pull /root/out.png ./out.png [--resume]

依赖：仅 paramiko（+ 标准库）。不要往系统 Python 装，见仓库 env-hygiene skill：
    ./.venv/Scripts/python -m pip install paramiko        # Windows
    ./.venv/bin/python -m pip install paramiko            # Linux / 麒麟
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import posixpath
import shlex
import socket
import sys
import threading
import time
from typing import NoReturn

try:
    import paramiko
except ImportError:  # pragma: no cover - 依赖缺失时给出可执行的修复提示
    sys.stderr.write(
        "缺少 paramiko。装到仓库内 venv（不要装进系统 Python）：\n"
        "  Windows        : ./.venv/Scripts/python -m pip install paramiko\n"
        "  Linux / 麒麟   : ./.venv/bin/python -m pip install paramiko\n"
        "若仓库根没有 .venv，先建一个：python -m venv .venv\n"
    )
    raise SystemExit(2)

DEFAULT_ALIAS = "radeon-cloud"
DEFAULT_REMOTE_WORKDIR = "/root"
CHUNK = 1 << 20  # 1 MiB
PROGRESS_MIN_INTERVAL = 2.0  # 秒，进度输出节流

# TOFU（trust-on-first-use）主机密钥登记簿：独立文件，不动用户已有的 known_hosts。
DEFAULT_KEY_REGISTRY = os.path.join(os.path.expanduser("~"), ".ssh", "known_hosts.amd-cloud")


# --------------------------------------------------------------------------- #
# 输出helpers
# --------------------------------------------------------------------------- #
def _setup_stdio() -> None:
    """Windows 控制台默认 GBK，直接 print 中文/远端 UTF-8 会 UnicodeEncodeError。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass


def eprint(*args, **kwargs) -> None:
    print(*args, file=sys.stderr, **kwargs)


def info(msg: str) -> None:
    print(msg, flush=True)


def die(msg: str, code: int = 1) -> NoReturn:
    eprint(f"[amd_cloud] ERROR: {msg}")
    raise SystemExit(code)


# --------------------------------------------------------------------------- #
# SSH 配置解析
# --------------------------------------------------------------------------- #
def ssh_config_path() -> str:
    return os.path.join(os.path.expanduser("~"), ".ssh", "config")


def _expand_identity(raw: str) -> str:
    """把 ssh config 里的 IdentityFile 展开成真实路径。

    Windows 上 `~/.ssh/id_ed25519` 和 `C:/Users/x/.ssh/id_ed25519` 两种写法都要认；
    ssh config 里也常见 `~/.ssh/xxx` 形式（OpenSSH 自己会展开，paramiko 不会）。
    """
    raw = raw.strip().strip('"')
    if raw.startswith("~"):
        raw = os.path.expanduser(raw)
    return os.path.abspath(raw)


class ResolvedHost:
    def __init__(self, alias: str, hostname: str, port: int, user: str, identity_files: list[str],
                 proxycommand: str | None, raw: dict):
        self.alias = alias
        self.hostname = hostname
        self.port = port
        self.user = user
        self.identity_files = identity_files
        self.proxycommand = proxycommand
        self.raw = raw

    @property
    def key(self) -> str:
        """known_hosts 风格的主机键：非 22 端口用 [host]:port。"""
        return self.hostname if self.port == 22 else f"[{self.hostname}]:{self.port}"

    def as_dict(self) -> dict:
        return {
            "alias": self.alias,
            "hostname": self.hostname,
            "port": self.port,
            "user": self.user,
            "identity_files": self.identity_files,
            "proxycommand": self.proxycommand,
        }


def resolve_host(alias: str, config_path: str | None = None) -> ResolvedHost:
    """用 paramiko.SSHConfig 解析 `~/.ssh/config` 里的别名，语义对齐 `ssh <alias>`。

    注意：paramiko **不会**自动读 ssh config，必须显式 lookup——这正是很多
    “本机明明能连，脚本却连不上” 的根因（端口轮换后仍用旧端口）。
    """
    path = config_path or ssh_config_path()
    opts: dict = {}
    if os.path.exists(path):
        cfg = paramiko.SSHConfig()
        with open(path, encoding="utf-8", errors="replace") as fh:
            cfg.parse(fh)
        opts = cfg.lookup(alias)

    hostname = opts.get("hostname") or alias
    try:
        port = int(opts.get("port") or 22)
    except ValueError:
        port = 22
    user = opts.get("user") or os.environ.get("USER") or os.environ.get("USERNAME") or "root"

    identity = opts.get("identityfile") or []
    if isinstance(identity, str):
        identity = [identity]
    identity_files = [_expand_identity(p) for p in identity]

    proxy = opts.get("proxycommand")
    return ResolvedHost(alias, hostname, port, user, identity_files, proxy, opts)


# --------------------------------------------------------------------------- #
# 主机密钥：TOFU，语义对齐 OpenSSH 的 accept-new
# --------------------------------------------------------------------------- #
def _registry_read(path: str) -> dict[str, str]:
    """返回 {hostkey: 公钥 blob}，只认我们写入的明文条目。

    OpenSSH 默认把 known_hosts 写成哈希条目（|1|salt|hash），无法反查，
    所以本工具自己维护一份明文登记簿，只用于**检测指纹变更**。
    """
    entries: dict[str, str] = {}
    if not os.path.exists(path):
        return entries
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            hosts, keytype, blob = parts[0], parts[1], parts[2]
            for h in hosts.split(","):
                entries[h] = f"{keytype} {blob}"
    return entries


def _registry_write(path: str, hostkey: str, keytype: str, blob: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(f"{hostkey} {keytype} {blob}\n")


def check_host_key(host: ResolvedHost, remote_key, registry: str, save: bool) -> None:
    """TOFU：没记录过就登记；记录过且不一致就直接拒绝（对齐 OpenSSH 的行为）。"""
    keytype = remote_key.get_name()
    blob = remote_key.get_base64()
    known = _registry_read(registry)
    previous = known.get(host.key)
    if previous and previous != f"{keytype} {blob}":
        die(
            f"远端主机密钥已变更（{host.key}）。\n"
            f"  记录值: {previous}\n"
            f"  当前值: {keytype} {blob}\n"
            "如果确认是模板重启导致的端口轮换，请执行：\n"
            f"  ssh-keygen -R \"{host.key}\"\n"
            f"  然后删除登记簿里的旧条目：\n"
            f"  python -c \"import re,io; p=r'{registry}'; "
            "s=open(p,encoding='utf-8').read(); "
            "open(p,'w',encoding='utf-8').write(re.sub(r'^%s .*\\n'%re.escape('%s'),'',s,flags=re.M))\"",
            code=3,
        )
    if not previous:
        fingerprint = ":".join(f"{b:02x}" for b in remote_key.get_fingerprint())
        eprint(f"[amd_cloud] 新主机密钥已登记（TOFU）: {host.key} SHA256:{fingerprint}")
        if save:
            _registry_write(registry, host.key, keytype, blob)


# --------------------------------------------------------------------------- #
# 连接
# --------------------------------------------------------------------------- #
class Cloud:
    """一次 SSH 连接。复用同一个 Transport，天然支持多路复用（并发 exec）。"""

    def __init__(self, host: ResolvedHost, args):
        self.host = host
        self.args = args
        self.client = paramiko.SSHClient()
        self.client.load_system_host_keys()
        self.client.set_missing_host_key_policy(paramiko.AutoAddPolicy())  # 真正的校验在 check_host_key
        pkey = None
        for cand in host.identity_files:
            if os.path.exists(cand):
                try:
                    pkey = paramiko.Ed25519Key.from_private_key_file(cand)
                except (paramiko.PasswordRequiredException, paramiko.SSHException, OSError):
                    try:
                        pkey = paramiko.RSAKey.from_private_key_file(cand)
                    except (paramiko.PasswordRequiredException, paramiko.SSHException, OSError):
                        pkey = None
                if pkey is not None:
                    break
        self.client.connect(
            hostname=host.hostname,
            port=host.port,
            username=host.user,
            pkey=pkey,
            key_filename=host.identity_files[0] if (pkey is None and host.identity_files) else None,
            timeout=args.connect_timeout,
            banner_timeout=args.connect_timeout,
            auth_timeout=args.connect_timeout,
            allow_agent=True,
            look_for_keys=True,
        )
        self.transport = self.client.get_transport()
        if self.transport is not None:
            self.transport.set_keepalive(30)
        self.sftp = None

    def sftp_client(self):
        if self.sftp is None:
            self.sftp = self.client.open_sftp()
        return self.sftp

    def close(self) -> None:
        try:
            if self.sftp is not None:
                self.sftp.close()
        except Exception:
            pass
        self.client.close()

    # -- 命令执行（边跑边收，stdout/stderr 合并，彻底避免管道死锁） --------- #
    def exec(self, command: str, timeout: float = 0, stdin_data: bytes | None = None) -> int:
        chan = self.transport.open_session()
        chan.set_combine_stderr(True)   # 一条流，不会出现 stderr 写满窗口的死锁
        chan.settimeout(1.0)
        chan.exec_command(command)

        # stdin 单独开线程送：远端不读完就会卡住发送端，而发送端卡住又会让
        # 我们读不到输出 —— 这正是 paramiko 最经典的死锁。这里让两个方向真正并发。
        if stdin_data is not None:
            def _feed():
                try:
                    chan.sendall(stdin_data)
                    chan.shutdown_write()   # 远端 bash -s 需要 EOF 才会继续
                except Exception:
                    pass
            threading.Thread(target=_feed, daemon=True).start()

        deadline = time.time() + timeout if timeout else None
        started = time.time()
        try:
            while True:
                got = False
                while chan.recv_ready():
                    data = chan.recv(65536)
                    if not data:
                        break
                    sys.stdout.buffer.write(data)
                    sys.stdout.buffer.flush()
                    got = True
                if chan.exit_status_ready() and not chan.recv_ready():
                    break
                if deadline and time.time() > deadline:
                    eprint(f"\n[amd_cloud] 超时 {timeout}s，中断远端命令")
                    chan.close()
                    return 124
                if not got:
                    time.sleep(0.1)
        except socket.timeout:
            pass
        finally:
            try:
                status = chan.recv_exit_status()
            except Exception:
                status = -1
            chan.close()
        eprint(f"[amd_cloud] 远端耗时 {time.time() - started:.1f}s，退出码 {status}")
        return status

    def capture(self, command: str) -> tuple[int, str]:
        """跑一条命令并把 stdout 收回来（stderr 合并进来）。"""
        chan = self.transport.open_session()
        chan.set_combine_stderr(True)
        chan.exec_command(command)
        chunks = []
        while True:
            if chan.recv_ready():
                data = chan.recv(65536)
                if not data:
                    break                      # EOF
                chunks.append(data)
                continue
            if chan.exit_status_ready():
                # exit-status 之前的数据都已进缓冲区，这里排空
                while chan.recv_ready():
                    data = chan.recv(65536)
                    if not data:
                        break
                    chunks.append(data)
                break
            time.sleep(0.05)
        status = chan.recv_exit_status()
        chan.close()
        return status, b"".join(chunks).decode("utf-8", errors="replace")


# --------------------------------------------------------------------------- #
# 传输
# --------------------------------------------------------------------------- #
def sha256_local(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def sha256_remote(cloud: Cloud, path: str) -> str:
    status, out = cloud.capture(f"sha256sum {shlex.quote(path)} 2>/dev/null || echo __NOSUM__")
    if status != 0 or "__NOSUM__" in out:
        return ""
    return out.split()[0].strip()


class Progress:
    def __init__(self, total: int, label: str):
        self.total = total
        self.done = 0
        self.label = label
        self.start = time.time()
        self.last = 0.0

    def update(self, n: int) -> None:
        self.done += n
        now = time.time()
        if now - self.last < PROGRESS_MIN_INTERVAL and self.done < self.total:
            return
        self.last = now
        elapsed = max(now - self.start, 1e-6)
        rate = self.done / elapsed
        pct = 100.0 * self.done / self.total if self.total else 0.0
        eta = (self.total - self.done) / rate if rate > 0 else 0
        eprint(f"\r[amd_cloud] {self.label}: {self.done / 1e6:.1f}/{self.total / 1e6:.1f} MB "
               f"({pct:.1f}%) {rate / 1e6:.1f} MB/s ETA {eta:.0f}s", end="")
        if self.done >= self.total:
            eprint()


def push(cloud: Cloud, local: str, remote: str, resume: bool, verify: bool) -> int:
    if not os.path.isfile(local):
        die(f"本地文件不存在: {local}")
    size = os.path.getsize(local)
    sftp = cloud.sftp_client()
    offset = 0
    try:
        st = sftp.stat(remote)
        if st.st_size == size:
            eprint("[amd_cloud] 远端已存在同尺寸文件，跳过传输（仍会做哈希校验）")
            offset = size
        elif st.st_size > size:
            die(f"远端文件比本地大（{st.st_size} > {size}），拒绝覆盖；先远端删除或加 --resume")
        elif resume:
            offset = st.st_size
            eprint(f"[amd_cloud] 续传：从 {offset / 1e6:.1f} MB 接着传")
    except FileNotFoundError:
        pass

    if offset < size:
        mode = "r+b" if offset else "wb"
        with open(local, "rb") as src:
            src.seek(offset)
            rf = sftp.file(remote, mode)
            try:
                rf.seek(offset)
            except OSError:
                pass
            prog = Progress(size, f"push {os.path.basename(local)}")
            prog.done = offset
            try:
                while True:
                    block = src.read(CHUNK)
                    if not block:
                        break
                    rf.write(block)
                    prog.update(len(block))
            finally:
                rf.close()

    if verify:
        local_sum = sha256_local(local)
        remote_sum = sha256_remote(cloud, remote)
        if not remote_sum:
            eprint("[amd_cloud] 远端没有 sha256sum，跳过校验")
        elif local_sum != remote_sum:
            die(f"哈希不一致：local={local_sum} remote={remote_sum}。"
                f"远端文件可能有脏数据，先删掉远端文件再重新 push（此时不要加 --resume）。")
        else:
            eprint(f"[amd_cloud] 哈希一致 sha256={local_sum}")
    return 0


def pull(cloud: Cloud, remote: str, local: str, resume: bool, verify: bool) -> int:
    sftp = cloud.sftp_client()
    st = sftp.stat(remote)
    total = st.st_size
    offset = 0
    if os.path.exists(local):
        have = os.path.getsize(local)
        if have == total:
            eprint(f"[amd_cloud] 本地已有同尺寸文件，跳过下载（仍会做哈希校验）")
            offset = total
        elif resume and have < total:
            offset = have
            eprint(f"[amd_cloud] 续传：从 {offset / 1e6:.1f} MB 接着拉")
        elif have > total:
            die(f"本地文件比远端大（{have} > {total}），拒绝覆盖；先删本地文件")
    os.makedirs(os.path.dirname(os.path.abspath(local)) or ".", exist_ok=True)
    if offset < total:
        rf = sftp.file(remote, "rb")
        try:
            rf.seek(offset)
            with open(local, "r+b" if offset else "wb") as dst:
                dst.seek(offset)
                prog = Progress(total, f"pull {os.path.basename(remote)}")
                prog.done = offset
                while True:
                    block = rf.read(CHUNK)
                    if not block:
                        break
                    dst.write(block)
                    prog.update(len(block))
        finally:
            rf.close()

    if verify:
        local_sum = sha256_local(local)
        remote_sum = sha256_remote(cloud, remote)
        if remote_sum and local_sum != remote_sum:
            die(f"哈希不一致：local={local_sum} remote={remote_sum}")
        if remote_sum:
            eprint(f"[amd_cloud] 哈希一致 sha256={local_sum}")
    return 0


# --------------------------------------------------------------------------- #
# 后台任务：log / pid / rc 三件套（替代不可靠的 pgrep）
# --------------------------------------------------------------------------- #
def job_paths(cloud: Cloud, name: str, workdir: str) -> dict[str, str]:
    base = posixpath.join(workdir, name)
    return {"log": base + ".log", "pid": base + ".pid", "rc": base + ".rc", "base": base}


def cmd_bg(cloud: Cloud, args) -> int:
    workdir = args.workdir
    name = args.name
    if not name or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for ch in name):
        die(f"任务名只能用字母/数字/._-，收到: {name!r}")
    command = " ".join(args.command)
    if not command.strip():
        die("没给命令。用法: bg <name> -- <command...>")
    paths = job_paths(cloud, name, workdir)
    # 用 base64 传递命令，彻底绕开三层引号地狱
    b64 = base64.b64encode(command.encode("utf-8")).decode("ascii")
    # inner 由内层 bash 执行：$$ 写自己的 PID，$? 写退出码
    inner = f"echo $$ > {shlex.quote(paths['pid'])}; echo {b64} | base64 -d | bash; echo $? > {shlex.quote(paths['rc'])}"
    # 整段用单引号传给外层 shell -> $ / $$ 不会被外层提前展开
    # setsid 让任务自成一个进程组（kill 能连子进程一起收），但不是所有镜像都有 setsid，
    # 缺失时退回普通 nohup（仍能脱离终端，代价是只能按 PID 杀）
    launch = (
        f"if command -v setsid >/dev/null 2>&1; then\n"
        f"  nohup setsid bash -c {shlex.quote(inner)} > {shlex.quote(paths['log'])} 2>&1 < /dev/null &\n"
        f"else\n"
        f"  nohup bash -c {shlex.quote(inner)} > {shlex.quote(paths['log'])} 2>&1 < /dev/null &\n"
        f"fi\n"
    )
    script = (
        f"cd {shlex.quote(workdir)} || exit 1\n"
        f"{launch}"
        f"sleep 0.5\n"
    )
    status, out = cloud.capture(script)
    if status != 0:
        die(f"后台启动失败: {out.strip()}")
    _, pid = cloud.capture(f"cat {shlex.quote(paths['pid'])} 2>/dev/null")
    eprint(f"[amd_cloud] 任务 {name} 已启动 pid={pid.strip()} log={paths['log']}")
    return 0


def cmd_status(cloud: Cloud, args) -> int:
    paths = job_paths(cloud, args.workdir, args.name)
    _, rc = cloud.capture(f"cat {shlex.quote(paths['rc'])} 2>/dev/null")
    if rc.strip().isdigit():
        info(f"{args.name}: 已结束，退出码 {rc.strip()}")
        return int(rc.strip())
    _, alive = cloud.capture(
        f"pid=$(cat {shlex.quote(paths['pid'])} 2>/dev/null); "
        f"if [ -n \"$pid\" ] && [ -d /proc/$pid ]; then echo RUNNING; "
        f"else echo UNKNOWN; fi"
    )
    state = alive.strip() or "UNKNOWN"
    _, extra = cloud.capture(
        f"pid=$(cat {shlex.quote(paths['pid'])} 2>/dev/null); "
        f"[ -n \"$pid\" ] && [ -r /proc/$pid/status ] && "
        f"grep -E '^(State|VmHWM)' /proc/$pid/status | tr '\\n' ' ' || true"
    )
    info(f"{args.name}: {state} {extra.strip()}")
    return 0 if state == "RUNNING" else 1


def cmd_log(cloud: Cloud, args) -> int:
    paths = job_paths(cloud, args.workdir, args.name)
    tail = f"tail -n {args.tail}" if args.tail else "cat"
    status, out = cloud.capture(f"{tail} {shlex.quote(paths['log'])} 2>/dev/null")
    sys.stdout.write(out)
    sys.stdout.flush()
    return status


def cmd_wait(cloud: Cloud, args) -> int:
    paths = job_paths(cloud, args.workdir, args.name)
    deadline = time.time() + args.timeout
    while True:
        _, rc = cloud.capture(f"cat {shlex.quote(paths['rc'])} 2>/dev/null")
        if rc.strip().isdigit():
            info(f"{args.name}: 退出码 {rc.strip()}")
            return int(rc.strip())
        if time.time() > deadline:
            eprint(f"[amd_cloud] 等待超时 {args.timeout}s，任务仍在跑（用 status/log 查看）")
            return 124
        time.sleep(2.0)


def cmd_kill(cloud: Cloud, args) -> int:
    paths = job_paths(cloud, args.workdir, args.name)
    # setsid 让任务自成一个进程组，kill 负 pid 才能连子进程一起收掉
    status, out = cloud.capture(
        f"pid=$(cat {shlex.quote(paths['pid'])} 2>/dev/null); "
        f"if [ -z \"$pid\" ]; then echo NOPID; "
        f"elif kill -TERM -- -$pid 2>/dev/null || kill -TERM $pid 2>/dev/null; then echo KILLED; "
        f"else echo FAILED; fi"
    )
    info(out.strip() or "no output")
    return 0


# --------------------------------------------------------------------------- #
# 子命令
# --------------------------------------------------------------------------- #
def cmd_config(args) -> int:
    host = resolve_host(args.alias, args.ssh_config)
    d = host.as_dict()
    d["key_registry"] = args.key_registry
    d["identity_files_present"] = [p for p in host.identity_files if os.path.exists(p)]
    d["identity_files_missing"] = [p for p in host.identity_files if not os.path.exists(p)]
    if args.json:
        import json
        info(json.dumps(d, indent=2, ensure_ascii=False))
        return 0
    info(f"alias        : {host.alias}")
    info(f"hostname     : {host.hostname}")
    info(f"port         : {host.port}")
    info(f"user         : {host.user}")
    info(f"known_hosts  : {host.key}")
    for p in host.identity_files:
        info(f"identityfile : {p} [{'OK' if os.path.exists(p) else 'MISSING'}]")
    if not host.identity_files:
        info("identityfile : (ssh config 未指定，靠 agent / 默认密钥)")
    if host.proxycommand:
        info(f"proxycommand : {host.proxycommand}  ← paramiko 不支持，需要另想办法")
    return 0


def cmd_doctor(args) -> int:
    info(f"python       : {sys.version.split()[0]} ({sys.executable})")
    info(f"paramiko     : {paramiko.__version__}")
    info(f"platform     : {sys.platform}")
    cfg = ssh_config_path()
    info(f"ssh config   : {cfg} [{'OK' if os.path.exists(cfg) else 'MISSING'}]")
    host = resolve_host(args.alias, args.ssh_config)
    info(f"alias        : {host.alias} -> {host.hostname}:{host.port} (user={host.user})")
    for p in host.identity_files:
        info(f"identityfile : {p} [{'OK' if os.path.exists(p) else 'MISSING'}]")
    try:
        with socket.create_connection((host.hostname, host.port), timeout=args.connect_timeout):
            info(f"tcp          : {host.hostname}:{host.port} 可达")
    except OSError as exc:
        info(f"tcp          : {host.hostname}:{host.port} 不可达 ({exc})")
        info("             端口每次启动 Template 都会变，先同步 ~/.ssh/config 里的 Port")
        return 1
    if args.connect:
        info("ssh          : 尝试建连 ...")
        cloud = Cloud(host, args)
        try:
            status, out = cloud.capture("uname -a; echo '--- rocm-smi ---'; rocm-smi 2>/dev/null | head -12")
            info(out.rstrip())
            info("ssh          : OK")
        finally:
            cloud.close()
    return 0


def cmd_exec(args) -> int:
    host = resolve_host(args.alias, args.ssh_config)
    cloud = Cloud(host, args)
    try:
        check_host_key(host, cloud.transport.get_remote_server_key(), args.key_registry, not args.no_save_host_key)
        if args.file:
            with open(args.file, "rb") as fh:
                payload = fh.read()
            command = "bash -s"
            if args.workdir:
                command = f"cd '{args.workdir}' && bash -s"
            return cloud.exec(command, timeout=args.timeout, stdin_data=payload)
        command = " ".join(args.command)
        if args.workdir:
            command = f"cd '{args.workdir}' && {command}"
        return cloud.exec(command, timeout=args.timeout)
    finally:
        cloud.close()


def cmd_push(args) -> int:
    host = resolve_host(args.alias, args.ssh_config)
    cloud = Cloud(host, args)
    try:
        check_host_key(host, cloud.transport.get_remote_server_key(), args.key_registry, not args.no_save_host_key)
        return push(cloud, args.local, args.remote, args.resume, not args.no_verify)
    finally:
        cloud.close()


def cmd_pull(args) -> int:
    host = resolve_host(args.alias, args.ssh_config)
    cloud = Cloud(host, args)
    try:
        check_host_key(host, cloud.transport.get_remote_server_key(), args.key_registry, not args.no_save_host_key)
        return pull(cloud, args.remote, args.local, args.resume, not args.no_verify)
    finally:
        cloud.close()


def cmd_bg_wrapper(args) -> int:
    host = resolve_host(args.alias, args.ssh_config)
    cloud = Cloud(host, args)
    try:
        check_host_key(host, cloud.transport.get_remote_server_key(), args.key_registry, not args.no_save_host_key)
        return cmd_bg(cloud, args)
    finally:
        cloud.close()


def cmd_status_wrapper(args) -> int:
    host = resolve_host(args.alias, args.ssh_config)
    cloud = Cloud(host, args)
    try:
        check_host_key(host, cloud.transport.get_remote_server_key(), args.key_registry, not args.no_save_host_key)
        return cmd_status(cloud, args)
    finally:
        cloud.close()


def cmd_log_wrapper(args) -> int:
    host = resolve_host(args.alias, args.ssh_config)
    cloud = Cloud(host, args)
    try:
        check_host_key(host, cloud.transport.get_remote_server_key(), args.key_registry, not args.no_save_host_key)
        return cmd_log(cloud, args)
    finally:
        cloud.close()


def cmd_wait_wrapper(args) -> int:
    host = resolve_host(args.alias, args.ssh_config)
    cloud = Cloud(host, args)
    try:
        check_host_key(host, cloud.transport.get_remote_server_key(), args.key_registry, not args.no_save_host_key)
        return cmd_wait(cloud, args)
    finally:
        cloud.close()


def cmd_kill_wrapper(args) -> int:
    host = resolve_host(args.alias, args.ssh_config)
    cloud = Cloud(host, args)
    try:
        check_host_key(host, cloud.transport.get_remote_server_key(), args.key_registry, not args.no_save_host_key)
        return cmd_kill(cloud, args)
    finally:
        cloud.close()


# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="amd_cloud.py",
        description="AMD Radeon Cloud 远程测试助手（paramiko）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("-a", "--alias", default=DEFAULT_ALIAS, help=f"ssh config 里的别名（默认 {DEFAULT_ALIAS}）")
    p.add_argument("--ssh-config", default=None, help="ssh config 路径（默认 ~/.ssh/config）")
    p.add_argument("--connect-timeout", type=float, default=15.0, help="连接/握手超时秒数（默认 15）")
    p.add_argument("--key-registry", default=DEFAULT_KEY_REGISTRY, help="TOFU 主机密钥登记簿路径")
    p.add_argument("--no-save-host-key", action="store_true", help="不把新主机密钥写进登记簿（仅本次会话信任）")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("config", help="打印解析出的连接参数（不连网）")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_config)

    sp = sub.add_parser("doctor", help="自检：依赖 / 配置 / 密钥 / TCP 可达")
    sp.add_argument("--connect", action="store_true", help="进一步实际建一次 SSH 连接")
    sp.set_defaults(func=cmd_doctor)

    sp = sub.add_parser("exec", help="跑一条远端命令（实时回显，退出码透传）")
    sp.add_argument("command", nargs="*", help="要执行的命令（会被拼成一行）")
    sp.add_argument("--file", help="本地脚本文件，喂给远端 bash -s")
    sp.add_argument("--workdir", default=None, help="先 cd 到该目录")
    sp.add_argument("--timeout", type=float, default=0, help="超时秒数，0 = 不限（默认 0）")
    sp.set_defaults(func=cmd_exec)

    sp = sub.add_parser("push", help="上传文件（SFTP，支持续传 + 哈希校验）")
    sp.add_argument("local")
    sp.add_argument("remote")
    sp.add_argument("--resume", action="store_true", help="远端已有部分内容时续传")
    sp.add_argument("--no-verify", action="store_true", help="跳过 sha256 校验")
    sp.set_defaults(func=cmd_push)

    sp = sub.add_parser("pull", help="下载文件（SFTP，支持续传 + 哈希校验）")
    sp.add_argument("remote")
    sp.add_argument("local")
    sp.add_argument("--resume", action="store_true", help="本地已有部分内容时续传")
    sp.add_argument("--no-verify", action="store_true", help="跳过 sha256 校验")
    sp.set_defaults(func=cmd_pull)

    sp = sub.add_parser("bg", help="后台跑一条命令，落 <name>.log / .pid / .rc")
    sp.add_argument("name")
    sp.add_argument("command", nargs=argparse.REMAINDER, help="-- 之后的命令")
    sp.add_argument("--workdir", default=DEFAULT_REMOTE_WORKDIR)
    sp.set_defaults(func=cmd_bg_wrapper)

    sp = sub.add_parser("status", help="看后台任务状态")
    sp.add_argument("name")
    sp.add_argument("--workdir", default=DEFAULT_REMOTE_WORKDIR)
    sp.set_defaults(func=cmd_status_wrapper)

    sp = sub.add_parser("log", help="看后台任务日志")
    sp.add_argument("name")
    sp.add_argument("--tail", type=int, default=50)
    sp.add_argument("--workdir", default=DEFAULT_REMOTE_WORKDIR)
    sp.set_defaults(func=cmd_log_wrapper)

    sp = sub.add_parser("wait", help="等后台任务结束")
    sp.add_argument("name")
    sp.add_argument("--timeout", type=float, default=1800.0)
    sp.add_argument("--workdir", default=DEFAULT_REMOTE_WORKDIR)
    sp.set_defaults(func=cmd_wait_wrapper)

    sp = sub.add_parser("kill", help="杀掉后台任务")
    sp.add_argument("name")
    sp.add_argument("--workdir", default=DEFAULT_REMOTE_WORKDIR)
    sp.set_defaults(func=cmd_kill_wrapper)

    return p


def main(argv: list[str] | None = None) -> int:
    _setup_stdio()
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        eprint("\n[amd_cloud] 已中断")
        return 130
    except paramiko.ssh_exception.AuthenticationException as exc:
        die(f"认证失败: {exc}", code=4)
    except paramiko.SSHException as exc:
        die(f"SSH 错误: {exc}", code=5)
    except OSError as exc:
        die(f"本地 IO 错误: {exc}", code=6)


if __name__ == "__main__":
    raise SystemExit(main())
