#!/usr/bin/env python3
"""Audit the `_ggml` ledger in `docs/develop/GGML_PARITY_BOUNDARY.md`.

Why this exists
---------------

The repository keeps a list of `_ggml`-suffixed functions -- the ones that
reproduce llama.cpp / ggml's *accumulation structure* so a path can be
compared with the reference bit for bit. The document states its own rule:

> **表里没有的 `_ggml` 函数一律视为未登记。**

That rule was enforced by hand, so it was only as strong as the last
editor. Three classes of drift are invisible to the compiler and to a
passing test suite:

1. **A new `_ggml` function is not registered.** The document says a
   function nobody wrote down is "unregistered", which in practice means
   nobody will ever look at whether it still has a reason to exist.
2. **A registered function is gone.** The row stays, describing a
   function that no longer exists, and the count in the introduction
   keeps claiming a number the code no longer has.
3. **The same name means two different things.** `dot_f32_ggml` exists in
   `src/ops/dot.rs` *and* in `src/ops/kernel/f32/ggml.rs`, with different
   signatures and different arithmetic; `dot_f16_ggml` exists in
   `src/ops/dot.rs` *and* in the Falcon-H1 trunk. The document has a
   section about exactly that trap -- and a row per location, so the
   ledger reads as if the names were unique.

The check is mechanical, and the judgement calls stay in the document:
every row keeps its "存在理由" (why the function exists) and its
"收口方向" (which way it is meant to go). This script only makes sure
that the ledger and the code still describe the same set of functions.

The census口径 is the one the document itself records:

* only **production** definitions count -- `#[cfg(test)]` blocks and the
  `tests.rs` / `matmul_tests.rs` / `*_tests.rs` files are excluded;
* `fn <name>_ggml...` counts whatever the prefix is (`pub(crate) fn`,
  `unsafe fn`, ...);
* the format helpers (`from_ggml`, `from_ggml_type`,
  `quantized_tensor_ggml_type_discriminator`) are not operators and are
  excluded by name;
* the GLSL shaders are scanned too -- `exp_ggml4` / `silu_ggml4` live in
  `shaders/glsl/exp_ggml.glsl` and the ledger registers them.

Usage:
    scripts/ggml_audit.py            # print the audit table
    scripts/ggml_audit.py --check    # fail when the ledger drifted
"""
from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
LEDGER = ROOT / "docs" / "develop" / "GGML_PARITY_BOUNDARY.md"
SOURCE_DIR = ROOT / "src"
SHADER_DIR = ROOT / "shaders" / "glsl"

# The test files the document's census excludes by name.
TEST_FILE_RE = re.compile(r"(^|/)(tests|matmul_tests|[a-z0-9_]+_tests)\.rs$")

# Names that end in `_ggml` but are not operators: they name a *format*
# conversion, not an accumulation order.
FORMAT_HELPERS = {
    "from_ggml",
    "from_ggml_type",
    "quantized_tensor_ggml_type_discriminator",
}

# Rust: `fn name(...)`, with any visibility / safety prefix.
RUST_FN_RE = re.compile(r"\bfn\s+([a-z0-9_]*_ggml[a-z0-9_]*)")
# GLSL: `void name(...)` / `float name(...)` / ...
GLSL_FN_RE = re.compile(
    r"\b(?:void|float|int|uint|bool|vec2|vec3|vec4|ivec2|ivec3|ivec4|mat2|mat3|mat4)\s+"
    r"([a-z0-9_]*_ggml[a-z0-9_]*)\s*\("
)


def strip_test_modules(text: str) -> str:
    """Drop the modules that only exist under `cfg(test)`.

    `#[cfg(test)]` and `#[cfg(all(test, ...))]` mark a module that never
    reaches a production build, so its functions are not part of the
    census. The braces are counted with a small scanner that skips string
    literals, character literals and comments -- a plain `count("{")`
    would stop at the first `}` inside a doc comment or a format string.
    """
    out: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        attribute = re.compile(r"#\s*\[\s*cfg\s*\(").search(text, index)
        if attribute is None:
            out.append(text[index:])
            break
        # The attribute's body may nest parentheses (`cfg(all(test, feature = "x"))`),
        # so the closing parenthesis has to be matched, not searched for.
        depth = 0
        cursor = attribute.end() - 1
        while cursor < length:
            if text[cursor] == "(":
                depth += 1
            elif text[cursor] == ")":
                depth -= 1
                if depth == 0:
                    break
            cursor += 1
        body = text[attribute.end() : cursor].strip()
        end = cursor + 1
        while end < length and text[end] in " \t":
            end += 1
        if end < length and text[end] == "]":
            end += 1
        # `cfg(test)` and `cfg(all(test, ...))` are test-only; `cfg(any(test, ...))`
        # is not (the module also builds without the test configuration).
        test_only = body == "test" or (
            body.startswith("all(") and "test" in body and not body.startswith("any(")
        )
        if not test_only:
            out.append(text[index:end])
            index = end
            continue
        out.append(text[index : attribute.start()])
        brace = text.find("{", end)
        if brace == -1:
            index = end
            continue
        depth = 0
        cursor = brace
        while cursor < length:
            char = text[cursor]
            if char == "/" and cursor + 1 < length and text[cursor + 1] == "/":
                cursor = text.find("\n", cursor)
                if cursor == -1:
                    cursor = length
                    continue
                continue
            if char == "/" and cursor + 1 < length and text[cursor + 1] == "*":
                end = text.find("*/", cursor + 2)
                cursor = length if end == -1 else end + 2
                continue
            if char == '"':
                cursor += 1
                while cursor < length:
                    if text[cursor] == "\\":
                        cursor += 2
                        continue
                    if text[cursor] == '"':
                        cursor += 1
                        break
                    cursor += 1
                continue
            if char == "'":
                # A character literal, or a lifetime tick. Both end at the
                # next tick that is not an escaped quote.
                cursor += 1
                while cursor < length:
                    if text[cursor] == "\\":
                        cursor += 2
                        continue
                    if text[cursor] == "'":
                        cursor += 1
                        break
                    cursor += 1
                continue
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    cursor += 1
                    break
            cursor += 1
        index = cursor
    return "".join(out)


def census() -> dict[str, set[str]]:
    """`<name>` -> the files that define it."""
    found: dict[str, set[str]] = {}

    for path in sorted(SOURCE_DIR.rglob("*.rs")):
        rel = path.relative_to(ROOT).as_posix()
        if TEST_FILE_RE.search(rel):
            continue
        text = strip_test_modules(path.read_text(encoding="utf-8", errors="replace"))
        for match in RUST_FN_RE.finditer(text):
            name = match.group(1)
            if name in FORMAT_HELPERS:
                continue
            found.setdefault(name, set()).add(rel)

    if SHADER_DIR.is_dir():
        for path in sorted(SHADER_DIR.glob("*.glsl")):
            rel = path.relative_to(ROOT).as_posix()
            text = path.read_text(encoding="utf-8", errors="replace")
            for match in GLSL_FN_RE.finditer(text):
                found.setdefault(match.group(1), set()).add(rel)

    return found


LEDGER_SECTION = "## 现状：已有的 `_ggml` 函数"


def ledger_rows() -> list[tuple[str, list[str], str, str, str]]:
    """The table rows: (name cell, names, location cell, reason, direction).

    Only the ledger's own table counts -- the document has other tables
    (the "同名不同义" section, the cost ledger of the Jina audio tower),
    and their cells mention ggml's *upstream* function names
    (`ggml_vec_dot_f16`), which are not this repository's functions.
    """
    text = LEDGER.read_text(encoding="utf-8")
    start = text.find(LEDGER_SECTION)
    if start == -1:
        return []
    section = text[start:]
    # The table ends with the next heading (the section heading itself is at
    # the start of the slice, so the search starts after it).
    heading = re.search(r"^## ", section[len(LEDGER_SECTION) :], flags=re.M)
    if heading is not None:
        section = section[: len(LEDGER_SECTION) + heading.start()]
    rows: list[tuple[str, list[str], str, str, str]] = []
    for line in section.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|") or not stripped.endswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if len(cells) < 4:
            continue
        name_cell, location, reason, direction = cells[0], cells[1], cells[2], cells[3]
        names = re.findall(r"`([^`]+)`", name_cell)
        # A glob (`q5_0::neon::*`) is a family, not a function.
        names = [name for name in names if not name.endswith("::*")]
        if not names:
            continue
        rows.append((name_cell, names, location, reason, direction))
    return rows


def registered_locations() -> dict[str, list[set[str]]]:
    """`<name>` -> the file sets of the rows that register it."""
    places: dict[str, list[set[str]]] = {}
    for _, names, location, _, _ in ledger_rows():
        files = set(re.findall(r"`([^`]*\.(?:rs|glsl))`", location))
        for name in names:
            places.setdefault(name, []).append(files)
    return places


def main() -> int:
    found = census()
    rows = ledger_rows()
    places = registered_locations()
    registered = set(places)

    missing = sorted(name for name in found if name not in registered)
    stale = sorted(name for name in registered if name not in found)
    mismatched = []
    for name in sorted(found):
        if name not in registered:
            continue
        actual = found[name]
        # A name that lives in more than one file has to be registered by a
        # row that lists **all** of them: two rows for one name is how the
        # reader ends up reading one of them and missing the other.
        covered = any(actual.issubset(files) for files in places[name])
        if not covered:
            mismatched.append((name, sorted(actual), sorted(set().union(*places[name]))))
    thin = [
        (name_cell, reason, direction)
        for name_cell, _, _, reason, direction in rows
        if not reason or not direction
    ]

    if "--check" in sys.argv:
        failed = False
        if missing:
            failed = True
            print("::error::these `_ggml` functions are not in the ledger; the document's "
                  "rule is that an unregistered function counts as unowned")
            for name in missing:
                print(f"  + {name}  ({', '.join(sorted(found[name]))})")
        if stale:
            failed = True
            print("::error::the ledger registers functions the code no longer has")
            for name in stale:
                print(f"  - {name}")
        if mismatched:
            failed = True
            print("::error::these functions live somewhere the ledger does not say; "
                  "either the location cell is wrong or the name is ambiguous "
                  "(the same name in two places means two different arithmetic)")
            for name, actual, claimed in mismatched:
                print(f"  ! {name}: in {', '.join(actual)}; the ledger says {', '.join(claimed)}")
        if thin:
            failed = True
            print("::error::every row needs a reason to exist and a direction to go")
            for name_cell, reason, direction in thin:
                print(f"  ? {name_cell}: reason={reason!r} direction={direction!r}")
        count = re.search(
            r"\*\*(\d+) 个\*\* `_ggml` 函数(?:，)?分布在 (\d+) 个文件",
            LEDGER.read_text(encoding="utf-8"),
        )
        if count is None:
            failed = True
            print("::error::the ledger's introduction no longer states the census "
                  "(\"**N 个** `_ggml` 函数、分布在 M 个文件\")")
        else:
            files = {path for paths in found.values() for path in paths}
            if int(count.group(1)) != len(found) or int(count.group(2)) != len(files):
                failed = True
                print(f"::error::the ledger says {count.group(1)} functions in "
                      f"{count.group(2)} files; the census finds {len(found)} in "
                      f"{len(files)}")
        if failed:
            print("::error::the reasons and the directions live in "
                  "docs/develop/GGML_PARITY_BOUNDARY.md")
            return 1
        print(f"the `_ggml` ledger matches the code ({len(found)} functions)")
        return 0

    files = {path for paths in found.values() for path in paths}
    print(f"{len(found)} production `_ggml` functions in {len(files)} files\n")
    for name in sorted(found):
        mark = " " if name in registered else "!"
        where = ", ".join(sorted(found[name]))
        print(f"{mark} {name:<44} {where}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
