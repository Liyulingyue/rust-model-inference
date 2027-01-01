#!/usr/bin/env python3
"""Audit the claims the documents make about the code.

Why this exists
---------------
The documents in this repository quote a lot of facts about the tree: how
many lines a file has, where a function lives, how a scratchpad buffer is
sized, how many oracle builders there are, what a table's columns are.
Every one of those numbers was measured **once**, by hand, and then left
there. A hand-measured number rots, and it rots quietly -- there is no
compiler to complain and no test to fail:

* `docs/develop/REFACTOR_PLAN.md` §1's GPU table: **11 of 12 rows wrong**
  (`src/vulkan/ops.rs` claims 15059 lines and has 28254);
* `docs/develop/MODEL_ORGANIZATION.md` §9.4's size table: **10 of 10 rows
  wrong** (`qwen35/vision/mod.rs` claims 2926 and has 4807);
* `src/app/cli.rs` and `src/app/text.rs` were split into directories, so
  every `path:line` pointer that named them is a dead pointer;
* the `max_n_in` rule in `src/core/scratchpad.rs` -- a local buffer width
  that exceeds the canonical expression is a heap corruption, and the
  canonical expression is written down in exactly one place;
* `docs/develop/REFERENCE_IMPLEMENTATIONS.md` says "~26 oracle builders"
  and lists 11 scripts as delegating to `qwen35/build_qwen35_oracle.sh`,
  of which 2 delegate.

This is the same failure mode as an oracle nobody re-runs
(`docs/develop/COMPLETED_NOTES.md` 4.102: that harness answered `0` for
every input because it never called `ggml_cpu_init()`). A measurement that
is never taken again is not a measurement.

So the checks are mechanical, one per class of claim:

1. **line counts** -- every table row with a "行数" column and every
   prose "`path`（N 行）" must quote the file's current line count, to
   within the tolerance below (the numbers are volatile; a number that is
   off by thousands is not);
2. **`path:line` pointers** -- the pointers in the documents that describe
   the *current* architecture must resolve to a file that exists, and the
   load-bearing ones must still point at the symbol they name;
3. **`max_n_in`** -- the local buffer width in every model forward must be
   no wider than the canonical expression, and every site that is not
   *exactly* the canonical expression is recorded below with a reason;
4. **oracle builders** -- the count and the delegation list in
   `docs/develop/REFERENCE_IMPLEMENTATIONS.md` must match the tree;
5. **markdown tables** -- every row of a table must have as many cells as
   its header, so a `|` inside a cell cannot blow a row apart.

Usage:
    scripts/doc_claim_audit.py            # print the audit table
    scripts/doc_claim_audit.py --check    # fail when the claims drifted
"""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

# The documents are read. `references/` is another project and `out/` holds
# the pull-request bodies; neither is part of this repository's own docs.
DOC_ROOTS = ["docs", "tools/oracle"]
SKIP_DIRS = {".git", "target", "node_modules", ".venv", "references", "out"}

# A path cell may be relative to the repository root, to `src/` or to
# `src/models/` (that is how `docs/develop/MODEL_ORGANIZATION.md` §9.4
# writes them).
PATH_ROOTS = [ROOT, ROOT / "src", ROOT / "src" / "models"]


# ---------------------------------------------------------------------------
# 1. line counts
# ---------------------------------------------------------------------------

# The census of `src/models/`, in the shape the documents quote it. The
# entry count is the number of model directories plus the model files that
# sit directly in `src/models/`; `mod.rs` is the module list and
# `template_text.rs` is a shared template, so neither is an architecture.
CENSUS_SENTENCE = re.compile(
    r"`src/models/`[^。\n]*?\*\*(\d+)\*\* 个条目、\*\*([\d,]+)\*\* 行"
)
CENSUS_FILES = [
    "docs/develop/MODEL_ORGANIZATION.md",
    "docs/develop/ARCHITECTURE_EVOLUTION.md",
]

# A prose claim of the shape "`src/main.rs`（2306 行）".
PROSE_COUNT = re.compile(r"`([A-Za-z0-9_./-]+\.(?:rs|py|sh))`（([\d,]+) 行）")


def count_lines(path: pathlib.Path) -> int:
    """`wc -l`: the number of newline-terminated lines."""
    with path.open("rb") as handle:
        return sum(chunk.count(b"\n") for chunk in iter(lambda: handle.read(1 << 20), b""))


# How far a quoted line count may be off before it counts as a lie.
#
# The exact number is **volatile**: `src/vulkan/ops.rs` grew by 294 lines
# while this pull request was open, because another pull request landed.
# A gate that demands the exact digit would therefore turn **every**
# change to those files into a documentation chore -- and the point of
# these numbers is not the digit, it is the *size class*: §9.4 compares
# them against the 1500-line warning line, and a reader wants to know
# whether a file is small, medium or huge.
#
# So the tolerance is 5% (at least 20 lines): a number that is off by
# thousands -- the failure this check exists for -- is flagged, while a
# number that is a couple of days stale is not.
LINE_COUNT_TOLERANCE = 0.05
LINE_COUNT_TOLERANCE_MIN = 20


def count_drifted(quoted: int, actual: int) -> bool:
    """Whether a quoted line count is too far off to be a rounding detail."""
    return abs(quoted - actual) > max(
        LINE_COUNT_TOLERANCE_MIN, LINE_COUNT_TOLERANCE * actual
    )


def models_census() -> tuple[int, int]:
    models = ROOT / "src" / "models"
    entries = len([p for p in models.iterdir() if p.is_dir()])
    entries += len(
        [
            p
            for p in models.iterdir()
            if p.is_file() and p.suffix == ".rs" and p.name not in ("mod.rs", "template_text.rs")
        ]
    )
    lines = sum(count_lines(p) for p in models.rglob("*.rs"))
    return entries, lines


# ---------------------------------------------------------------------------
# 2. `path:line` pointers
# ---------------------------------------------------------------------------

# The documents that describe the **current** architecture. Their
# `path:line` pointers are claims about the code as it is now, so they have
# to resolve.
#
# `docs/develop/MODEL_ORGANIZATION.md` and `docs/develop/REFACTOR_PLAN.md`
# are deliberately *not* in this list: their pointers sit in the migration
# plan and in the records of the steps that were executed, and those
# describe the code as it was. (`REFACTOR_PLAN.md` §1's line counts are
# checked above; the pointers in its plan sections are history.)
POINTER_DOCS = [
    "docs/develop/ARCHITECTURE.md",
    "docs/develop/PREFILL_ABSTRACTION.md",
    "docs/develop/GGUFRS.md",
]

POINTER_PATTERN = re.compile(r"`?([A-Za-z0-9_./-]+\.(?:rs|py|sh)):(\d+)(?:-(\d+))?`?")

# The load-bearing pointers: the file must exist **and** the symbol must
# still be there. A pointer that names a function has to keep pointing at
# that function, not at whatever moved into its place.
#
# (document, pointer as the document writes it, symbol)
LOAD_BEARING_POINTERS = [
    (
        "docs/develop/ARCHITECTURE.md",
        "src/app/text/template_cli.rs:151",
        "init_rayon_global_pool",
        "CLI 启动期对齐 rayon 全局池的线程数",
    ),
    (
        "docs/develop/ARCHITECTURE.md",
        "src/app/cli/helpers.rs:83",
        "init_rayon_global_pool",
        "rayon 全局池的初始化函数本身",
    ),
    (
        "docs/develop/ARCHITECTURE.md",
        "src/app/cli/types.rs:470",
        "DEFAULT_MAX_CONTEXT",
        "`--max-context` 的默认值 8192",
    ),
    (
        "docs/develop/ARCHITECTURE.md",
        "src/app/cli/parse.rs",
        '"--model"',
        "CLI 参数解析",
    ),
    (
        "docs/develop/ARCHITECTURE.md",
        "src/core/thread_pool.rs:36-80",
        "Two-pool concurrency model",
        "两套线程池的现状与统一方向",
    ),
    (
        "docs/develop/PREFILL_ABSTRACTION.md",
        "src/app/jev/single/llama.rs:191",
        "run_forward_logits_llama_with_batch",
        "JEV 路径上的 llama 批量前向",
    ),
    (
        "docs/develop/PREFILL_ABSTRACTION.md",
        "src/models/llama/trunk/forward.rs:2218",
        "run_forward_logits_llama_with_batch",
        "批量前向的入口（session 优先，失败回落旧路径）",
    ),
    (
        "docs/develop/PREFILL_ABSTRACTION.md",
        "src/models/lfm2/trunk/forward.rs:1411",
        "prefill_chunks",
        "lfm2（lfm25 复用它）的分块 prefill 包装",
    ),
    (
        "docs/develop/PREFILL_ABSTRACTION.md",
        "src/models/lfm2moe/trunk/forward.rs:260",
        "prefill_chunks",
        "lfm2moe 的分块 prefill 包装",
    ),
    (
        "docs/develop/GGUFRS.md",
        "src/main.rs:709",
        "z_image_cli_options_with_sampling",
        "Z-Image 的 CLI 选项解析",
    ),
    (
        "docs/develop/GGUFRS.md",
        "src/app/cli/parse.rs:626-639",
        '"--vae"',
        "Z-Image 的三个 GGUF 参数",
    ),
]


# ---------------------------------------------------------------------------
# 3. `max_n_in`
# ---------------------------------------------------------------------------

# The canonical expression, from `src/core/scratchpad.rs`:
#     `max_n_in` is therefore `(n_embd * 3).max(n_embd_q).max(n_ff)`
#
# A local `max_n_in` becomes a **slice view** of the scratchpad's `q8_buf`,
# so a local that is *wider* than the canonical expression writes past the
# allocation -- the heap corruption the comment there warns about. A local
# that is narrower is safe on the scratchpad's side, but it has to be
# narrower on purpose: the model must not write a row wider than its own
# view. Every site that is not exactly the canonical expression is listed
# below with the reason.
#
# (file, the normalized expression, the number of sites with it, the reason)
MAX_N_IN_SITES = [
    (
        "src/models/lfm2/trunk/forward.rs",
        "(n_embd*3).max(n_embd_q).max(n_ff)",
        2,
        "规范形式",
    ),
    (
        "src/models/lfm2/trunk/forward.rs",
        "(n_embd*3).max(n_ff)",
        1,
        "这个 forward 只写 FFN 侧的行（没有 attention 投影），少一个 q 宽度",
    ),
    (
        "src/models/lfm2moe/trunk/forward.rs",
        "(n_embd*3).max(n_embd_q).max(n_ff)",
        2,
        "规范形式",
    ),
    (
        "src/models/lfm2moe/trunk/forward.rs",
        "(n_embd*3).max(n_ff)",
        1,
        "专家侧的行，没有 attention 投影",
    ),
    (
        "src/models/llama/trunk/session.rs",
        "n_embd_q.max(n_ff).max(n_embd*3)",
        1,
        "规范形式（顺序不同）",
    ),
    (
        "src/models/llama/trunk/session.rs",
        "n_embd_q.max(n_ff)",
        1,
        "llama 没有 shortconv，`n_embd * 3` 那项用不上",
    ),
    (
        "src/models/llama/trunk/forward.rs",
        "n_embd_q.max(n_ff)",
        2,
        "同上：llama 没有 shortconv",
    ),
    (
        "src/models/qwen3/trunk/session.rs",
        "n_embd_q.max(n_attn).max(n_ff)",
        1,
        "`n_attn` 与 `n_embd_q` 是同一个量（attention 输出宽度）；qwen3 没有 shortconv",
    ),
    (
        "src/models/qwen3/trunk/prefill.rs",
        "n_embd.max(n_attn).max(n_ff)",
        1,
        "qwen3 没有 shortconv，`n_embd` 那一项用不上",
    ),
    (
        "src/models/qwen3/tts/talker.rs",
        "n_embd_q.max(n_attn).max(n_ff)",
        1,
        "同 qwen3 session：`n_attn` 是 `n_embd_q` 的另一个名字",
    ),
    (
        "src/models/vibevoice_asr/llm.rs",
        "n_embd_q.max(n_attn).max(n_ff)",
        1,
        "同 qwen3 session",
    ),
    (
        "src/models/spark/trunk/forward.rs",
        "n_embd_q().max(n_ff).max(n_embd)",
        1,
        "spark 没有 shortconv；`n_embd` 那一项用不上",
    ),
    (
        "src/models/lfm2moe/trunk/session.rs",
        "(n_embd*3).max(n_head*n_embd_head_k).max(n_ff)",
        1,
        "MoE 的 KV 宽度按 GQA 的 kv 头算，比 `n_embd_q` 窄",
    ),
    (
        "src/models/xing4_0/trunk/forward.rs",
        "n_embd.max(n_head*n_embd_head_qk()).max(attn_out_w).max(ffn_w).max(q_lat_w)",
        1,
        "架构特有的宽度（注意力输出 / FFN / LoRA 潜变量），都 ≤ 规范式的对应项",
    ),
    (
        "src/models/dflash/trunk/scratch.rs",
        "n_embd.max(n_embd_q).max(n_ff).max(target_layers.len()*n_embd).max(markov_rank).max(n_embd+markov_rank)",
        1,
        "编码器的融合输入与 Markov 投影；层数 × n_embd 那项是该模型特有的写入宽度",
    ),
]

# The canonical roles a term may play. `embd3` is the shortconv in-proj
# width (`n_embd * 3`); a term that is a *narrower* stand-in for it
# (`n_embd`) is allowed, a wider one is not.
CANONICAL_ROLES = {"embd3": 3, "q": 1, "ff": 1}

# How a term is recognised. The names are the ones the models use.
TERM_ROLES = {
    "n_embd": "embd3",
    "n_embd_q": "q",
    "n_attn": "q",
    "n_ff": "ff",
}


# ---------------------------------------------------------------------------
# 4. oracle builders
# ---------------------------------------------------------------------------

ORACLE = ROOT / "tools" / "oracle"
BUILD_NAME = "build*.sh"

# The shared script every builder is supposed to go through.
SHARED_BUILDER = "shared/build_llama_oracle.sh"
QWEN35_BUILDER = "qwen35/build_qwen35_oracle.sh"

# The documents' claim about the builders, in the shape the script reads.
BUILDER_CLAIM = re.compile(
    r"仓库里编 llama\.cpp 的 oracle 构建脚本有\s*\*?\*?(\d+)\*?\*?\s*个"
)
DELEGATION_CLAIM = re.compile(
    r"\*\*委托 `qwen35/build_qwen35_oracle\.sh`\*\*：([^\n。]*)"
)


# ---------------------------------------------------------------------------
# 5. markdown tables
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def is_skipped(path: pathlib.Path) -> bool:
    parts = path.relative_to(ROOT).parts
    return bool(SKIP_DIRS & set(parts))


def markdown_files() -> list[pathlib.Path]:
    files: list[pathlib.Path] = []
    for base in DOC_ROOTS:
        directory = ROOT / base
        if not directory.is_dir():
            continue
        files.extend(path for path in sorted(directory.rglob("*.md")) if not is_skipped(path))
    return files


def cells(line: str) -> list[str]:
    """The cells of a markdown table row.

    A `\\|` inside a cell is an escaped pipe and does not end the cell.
    """
    body = line.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|"):
        body = body[:-1]
    out: list[str] = []
    current: list[str] = []
    index = 0
    while index < len(body):
        char = body[index]
        if char == "\\" and index + 1 < len(body) and body[index + 1] == "|":
            current.append("|")
            index += 2
            continue
        if char == "|":
            out.append("".join(current).strip())
            current = []
            index += 1
            continue
        current.append(char)
        index += 1
    out.append("".join(current).strip())
    return out


def is_separator(line: str) -> bool:
    return bool(re.match(r"^\|[\s:\-|]+\|$", line.strip()))


def table_rows(text: str) -> list[tuple[int, list[str], list[list[str]]]]:
    """Every table in the text: (header line number, header cells, rows)."""
    lines = text.splitlines()
    tables: list[tuple[int, list[str], list[list[str]]]] = []
    index = 0
    while index < len(lines) - 1:
        if lines[index].startswith("|") and is_separator(lines[index + 1]):
            header = cells(lines[index])
            rows: list[list[str]] = []
            header_line = index + 1
            index += 2
            while index < len(lines) and lines[index].startswith("|"):
                rows.append(cells(lines[index]))
                index += 1
            tables.append((header_line, header, rows))
            continue
        index += 1
    return tables


def path_from_cell(cell: str) -> str | None:
    """The path a cell names, if it names one."""
    text = cell.strip()
    if text.startswith("`"):
        end = text.find("`", 1)
        if end < 0:
            return None
        text = text[1:end]
    else:
        parts = text.split()
        text = parts[0] if parts else ""
    text = text.strip().rstrip("/")
    if not text or ("/" not in text and "." not in text):
        return None
    return text


def resolve(path_text: str) -> pathlib.Path | None:
    for base in PATH_ROOTS:
        candidate = base / path_text
        if candidate.exists():
            return candidate
    return None


def number_from_cell(cell: str) -> int | None:
    text = cell.strip().strip("`").replace(",", "").replace(" ", "")
    if not re.fullmatch(r"\d+", text):
        return None
    return int(text)


def record(kind: str, doc: str, line: int, what: str, quoted: str, actual: str, ok: bool) -> dict:
    return {
        "kind": kind,
        "doc": doc,
        "line": line,
        "what": what,
        "quoted": quoted,
        "actual": actual,
        "ok": ok,
    }


# ---------------------------------------------------------------------------
# check 1: line counts
# ---------------------------------------------------------------------------


def audit_line_counts() -> list[dict]:
    records: list[dict] = []
    for path in markdown_files():
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(ROOT).as_posix()
        for header_line, header, rows in table_rows(text):
            if "行数" not in header:
                continue
            column = header.index("行数")
            for offset, row in enumerate(rows):
                if len(row) <= column:
                    continue
                quoted = number_from_cell(row[column])
                if quoted is None:
                    continue
                target = None
                for cell in row:
                    path_text = path_from_cell(cell)
                    if path_text is None:
                        continue
                    target = resolve(path_text)
                    if target is not None:
                        break
                if target is None:
                    # A row that names no path in the tree: a historical
                    # table (`docs/usage/jev.md`) or a prose row.
                    continue
                if target.is_file():
                    actual = count_lines(target)
                else:
                    members = sorted(p for p in target.glob("*.rs") if p.is_file())
                    actual = sum(count_lines(p) for p in members)
                    missing = [p.name for p in members if p.name not in " ".join(row)]
                    if missing:
                        records.append(
                            record(
                                "行数",
                                rel,
                                header_line + 1 + offset,
                                f"{target.relative_to(ROOT).as_posix()}（目录行未列出：{', '.join(missing)}）",
                                str(quoted),
                                str(actual),
                                False,
                            )
                        )
                        continue
                records.append(
                    record(
                        "行数",
                        rel,
                        header_line + 1 + offset,
                        target.relative_to(ROOT).as_posix(),
                        str(quoted),
                        str(actual),
                        not count_drifted(quoted, actual),
                    )
                )
        # the prose form: `src/main.rs`（2306 行）
        for number, line in enumerate(text.splitlines(), 1):
            for match in PROSE_COUNT.finditer(line):
                target = resolve(match.group(1))
                if target is None or not target.is_file():
                    continue
                quoted = int(match.group(2).replace(",", ""))
                actual = count_lines(target)
                records.append(
                    record(
                        "行数",
                        rel,
                        number,
                        target.relative_to(ROOT).as_posix(),
                        str(quoted),
                        str(actual),
                        not count_drifted(quoted, actual),
                    )
                )
    entries, lines = models_census()
    for name in CENSUS_FILES:
        path = ROOT / name
        if not path.is_file():
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            match = CENSUS_SENTENCE.search(line)
            if not match:
                continue
            quoted_entries = int(match.group(1))
            quoted_lines = int(match.group(2).replace(",", ""))
            records.append(
                record(
                    "行数",
                    name,
                    number,
                    "src/models/ 的条目数与行数",
                    f"{quoted_entries} 个条目 / {quoted_lines} 行",
                    f"{entries} 个条目 / {lines} 行",
                    quoted_entries == entries and quoted_lines == lines,
                )
            )
    return records


# ---------------------------------------------------------------------------
# check 2: `path:line` pointers
# ---------------------------------------------------------------------------


def audit_pointers() -> list[dict]:
    records: list[dict] = []
    for name in POINTER_DOCS:
        path = ROOT / name
        if not path.is_file():
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for match in POINTER_PATTERN.finditer(line):
                target = resolve(match.group(1))
                if target is None or not target.is_file():
                    records.append(
                        record(
                            "指针",
                            name,
                            number,
                            match.group(0),
                            "文件存在",
                            "文件不在树里",
                            False,
                        )
                    )
    for name, pointer, symbol, why in LOAD_BEARING_POINTERS:
        path = ROOT / name
        text = path.read_text(encoding="utf-8") if path.is_file() else ""
        quoted = pointer in text
        target = resolve(pointer.split(":")[0])
        found = False
        if target is not None and target.is_file():
            found = symbol in target.read_text(encoding="utf-8")
        records.append(
            record(
                "指针",
                name,
                0,
                f"{pointer}（{why}）",
                "文档写着，且符号还在" if quoted else "文档里没有这个指针",
                "符号还在" if found else "符号不见了",
                quoted and found,
            )
        )
    return records


# ---------------------------------------------------------------------------
# check 3: `max_n_in`
# ---------------------------------------------------------------------------

MAX_N_IN_SITE = re.compile(r"let\s+(?:_)?max_n_in\s*=\s*(.+?);", re.S)


def normalize_max_n_in(expr: str) -> str:
    """The expression as a comparable string: no spaces, no field prefixes."""
    text = re.sub(r"\s+", "", expr)
    text = text.replace("cfg.", "").replace("config.", "").replace("self.", "")
    return text


def strip_outer_parens(text: str) -> str:
    """`(x)` -> `x`, when the parens wrap the whole term."""
    text = text.strip()
    while text.startswith("(") and text.endswith(")"):
        depth = 0
        for index, char in enumerate(text):
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0 and index != len(text) - 1:
                    return text
        text = text[1:-1].strip()
    return text


def max_n_in_terms(expr: str) -> list[str]:
    """The terms of a `max(...)` chain, outermost first.

    `a.max(b).max(c)` -> `[a, b, c]`; `(a * 3).max(b)` -> `[a * 3, b]`.
    """
    expr = expr.strip()
    args: list[str] = []
    current = ""
    index = 0
    while index < len(expr):
        if expr.startswith(".max(", index):
            args.append(current)
            current = ""
            index += len(".max(")
            depth = 1
            while index < len(expr) and depth:
                char = expr[index]
                if char == "(":
                    depth += 1
                elif char == ")":
                    depth -= 1
                if depth:
                    current += char
                index += 1
            continue
        current += expr[index]
        index += 1
    args.append(current)
    return [strip_outer_parens(arg) for arg in args if arg.strip()]


def term_role(term: str) -> tuple[str | None, int]:
    """(role, multiplier) of a term, or (None, 0) when it is not one."""
    match = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)(?:\*(\d+))?", term)
    if not match:
        return None, 0
    name = match.group(1)
    multiplier = int(match.group(2)) if match.group(2) else 1
    role = TERM_ROLES.get(name)
    return role, multiplier


def audit_max_n_in() -> list[dict]:
    records: list[dict] = []
    found: dict[tuple[str, str], int] = {}
    for path in sorted((ROOT / "src" / "models").rglob("*.rs")):
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(ROOT).as_posix()
        for match in MAX_N_IN_SITE.finditer(text):
            expr = match.group(1)
            normalized = normalize_max_n_in(expr)
            key = (rel, normalized)
            found[key] = found.get(key, 0) + 1
            line = text[: match.start()].count("\n") + 1
            terms = max_n_in_terms(normalized)
            roles = [(term, *term_role(term)) for term in terms]
            # A term the canonical expression does not know is a width of
            # that model alone; the judgement below is what covers it.
            model_specific = [term for term, role, _ in roles if role is None]
            too_wide = []
            for term, role, multiplier in roles:
                if role is None:
                    continue
                if multiplier > CANONICAL_ROLES[role]:
                    too_wide.append(f"{term}（比规范式的 {role} 宽）")
            if model_specific:
                records.append(
                    record(
                        "max_n_in",
                        rel,
                        line,
                        normalized,
                        "模型特有的宽度（由下面的逐条 judgement 覆盖）",
                        "、".join(model_specific),
                        True,
                    )
                )
            else:
                records.append(
                    record(
                        "max_n_in",
                        rel,
                        line,
                        normalized,
                        "每一项都不比规范式宽",
                        "、".join(too_wide) if too_wide else "每一项都不比规范式宽",
                        not too_wide,
                    )
                )
    # the judgement: every site has to be recorded below
    baseline = {(path, expr): count for path, expr, count, _ in MAX_N_IN_SITES}
    for key, count in sorted(found.items()):
        path, expr = key
        recorded = baseline.get(key, 0)
        records.append(
            record(
                "max_n_in",
                path,
                0,
                expr,
                f"记了 {recorded} 处",
                f"树里有 {count} 处",
                recorded == count,
            )
        )
    for key, count in sorted(baseline.items()):
        if key not in found:
            records.append(
                record(
                    "max_n_in",
                    key[0],
                    0,
                    key[1],
                    f"记了 {count} 处",
                    "树里没有这一处",
                    False,
                )
            )
    return records


# ---------------------------------------------------------------------------
# check 4: oracle builders
# ---------------------------------------------------------------------------


def oracle_builders() -> list[str]:
    """Every script under `tools/oracle/` that builds a ggml checkout."""
    found = []
    for path in sorted(ORACLE.rglob(BUILD_NAME)):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if not any(marker in text for marker in ("cmake -S", "llama.cpp", "ggml")):
            continue
        found.append(path.relative_to(ROOT).as_posix())
    return found


def llama_cpp_builders() -> list[str]:
    """The builders that produce a llama.cpp oracle.

    Either they build the `llama-eval-callback` target themselves, or they
    call one of the two scripts that do.
    """
    out = []
    for name in oracle_builders():
        text = (ROOT / name).read_text(encoding="utf-8")
        if (
            "llama-eval-callback" in text
            or SHARED_BUILDER in text
            or QWEN35_BUILDER in text
        ):
            out.append(name)
    return out


def delegating_builders() -> list[str]:
    out = []
    for name in oracle_builders():
        text = (ROOT / name).read_text(encoding="utf-8")
        if QWEN35_BUILDER in text and name != QWEN35_BUILDER:
            out.append(name)
    return out


def audit_oracle_builders() -> list[dict]:
    records: list[dict] = []
    path = ROOT / "docs/develop/REFERENCE_IMPLEMENTATIONS.md"
    if not path.is_file():
        return records
    text = path.read_text(encoding="utf-8")
    builders = llama_cpp_builders()
    delegating = delegating_builders()

    match = BUILDER_CLAIM.search(text)
    if match:
        quoted = int(match.group(1))
        records.append(
            record(
                "oracle",
                "docs/develop/REFERENCE_IMPLEMENTATIONS.md",
                text[: match.start()].count("\n") + 1,
                "编 llama.cpp 的 oracle 构建脚本个数",
                str(quoted),
                str(len(builders)),
                quoted == len(builders),
            )
        )
    else:
        records.append(
            record(
                "oracle",
                "docs/develop/REFERENCE_IMPLEMENTATIONS.md",
                0,
                "编 llama.cpp 的 oracle 构建脚本个数",
                "文档里没有这句话",
                str(len(builders)),
                False,
            )
        )

    match = DELEGATION_CLAIM.search(text)
    if match:
        quoted_names = sorted(set(re.findall(r"`([^`]+)`", match.group(1))))
        normalized = sorted(name.replace("-", "/") for name in quoted_names)
        expected = sorted(
            name[len("tools/oracle/") :].replace("build_oracle.sh", "").replace("build_oracles.sh", "").rstrip("/")
            for name in delegating
        )
        records.append(
            record(
                "oracle",
                "docs/develop/REFERENCE_IMPLEMENTATIONS.md",
                text[: match.start()].count("\n") + 1,
                "委托 qwen35/build_qwen35_oracle.sh 的脚本",
                "、".join(normalized),
                "、".join(expected),
                normalized == expected,
            )
        )
    else:
        records.append(
            record(
                "oracle",
                "docs/develop/REFERENCE_IMPLEMENTATIONS.md",
                0,
                "委托 qwen35/build_qwen35_oracle.sh 的脚本",
                "文档里没有这一段",
                "、".join(delegating),
                False,
            )
        )
    return records


# ---------------------------------------------------------------------------
# check 5: markdown tables
# ---------------------------------------------------------------------------


def audit_tables() -> tuple[list[dict], int]:
    records: list[dict] = []
    checked = 0
    for path in markdown_files():
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(ROOT).as_posix()
        for header_line, header, rows in table_rows(text):
            width = len(header)
            for offset, row in enumerate(rows):
                checked += 1
                if len(row) == width:
                    continue
                records.append(
                    record(
                        "表格",
                        rel,
                        header_line + 1 + offset,
                        row[0][:40] if row else "",
                        f"这一行有 {len(row)} 列",
                        f"表头有 {width} 列",
                        False,
                    )
                )
    return records, checked


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main(argv: list[str]) -> int:
    check = "--check" in argv
    table_records, table_rows_checked = audit_tables()
    records = (
        audit_line_counts()
        + audit_pointers()
        + audit_max_n_in()
        + audit_oracle_builders()
        + table_records
    )

    kinds = [
        ("行数", "quoted line counts"),
        ("指针", "`path:line` pointers"),
        ("max_n_in", "`max_n_in` sites"),
        ("oracle", "oracle builder claims"),
    ]
    bad = 0
    for kind, label in kinds:
        subset = [r for r in records if r["kind"] == kind]
        drifted = [r for r in subset if not r["ok"]]
        bad += len(drifted)
        print(f"{label}: {len(subset)} claims, {len(drifted)} drifted")
        for entry in drifted:
            print(
                f"  {entry['doc']}:{entry['line']}  {entry['what']}\n"
                f"      quoted: {entry['quoted']}\n"
                f"      actual: {entry['actual']}"
            )
    drifted_tables = [r for r in table_records if not r["ok"]]
    bad += len(drifted_tables)
    print(f"markdown table rows: {table_rows_checked} rows, {len(drifted_tables)} drifted")
    for entry in drifted_tables:
        print(
            f"  {entry['doc']}:{entry['line']}  {entry['what']}\n"
            f"      quoted: {entry['quoted']}\n"
            f"      actual: {entry['actual']}"
        )

    if check and bad:
        print()
        print(f"{bad} claim(s) in the documents no longer hold")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
