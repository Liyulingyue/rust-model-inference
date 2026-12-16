#!/usr/bin/env python3
"""Print the test modules that only exist on aarch64, one module path per line.

A test module is aarch64-only when the file it lives in is behind a
file-level `#![cfg(... target_arch = "aarch64" ...)]`, or when the module
itself is behind a `#[cfg(... target_arch = "aarch64" ...)]`.

Those tests never run on an x86 runner -- the code they cover does not even
exist there -- so the only place they can run is the aarch64 job's
emulator. `scripts/ci-aarch64-suite.sh` uses this list to check that every
one of them is in the emulator's filter list.

Usage: scripts/aarch64_only_tests.py [source directory]
"""
import pathlib
import re
import sys


def module_path(path: pathlib.Path) -> str:
    """The module path a file's contents live at."""
    parts = list(path.parts)
    if parts[0] == "src":
        parts = parts[1:]
    if parts[-1] in ("mod.rs", "lib.rs"):
        parts = parts[:-1]
    else:
        parts[-1] = parts[-1][: -len(".rs")]
    return "::".join(parts)


def attributes_before(text: str, position: int) -> list[str]:
    """The attribute block that ends right before `position`."""
    attributes: list[str] = []
    index = position
    while True:
        close = text.rfind("]", 0, index)
        if close < 0:
            return attributes
        open_ = text.rfind("#[", 0, close)
        if open_ < 0:
            return attributes
        attributes.insert(0, text[open_ : close + 1])
        index = open_
        if text[index].strip():
            return attributes


def body_of(text: str, start: int) -> str:
    """The text between the braces of a module body."""
    depth, index = 1, start
    while index < len(text) and depth:
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
        index += 1
    return text[start:index]


def is_aarch64(block: str) -> bool:
    return 'target_arch = "aarch64"' in block


def file_level_gate(text: str) -> bool:
    """Whether the file itself is behind an aarch64-only `#![cfg(...)]`.

    An inner attribute can only appear before the first item, so the first
    `#![cfg(` in the file is the one that counts. The block may span
    several lines, so the brackets are matched rather than cut at the
    newline.
    """
    index = text.find("#![cfg(")
    if index < 0:
        return False
    depth, position = 0, index + len("#![cfg(") - 1
    while position < len(text):
        if text[position] == "(":
            depth += 1
        elif text[position] == ")":
            depth -= 1
            if depth == 0:
                return is_aarch64(text[index : position + 1])
        position += 1
    return False


def main() -> int:
    root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "src")
    found: set[str] = set()
    for path in sorted(root.rglob("*.rs")):
        text = path.read_text(encoding="utf-8", errors="replace")
        # A file-level gate covers everything in the file.
        file_gate = file_level_gate(text)
        for match in re.finditer(r"^\s*mod\s+(\w+)\s*\{", text, re.M):
            name = match.group(1)
            attributes = attributes_before(text, match.start())
            if not (file_gate or any(is_aarch64(a) for a in attributes)):
                continue
            body = body_of(text, match.end())
            tests = body.count("#[test]") + body.count("#[tokio::test]")
            if not tests:
                continue
            base = module_path(path)
            found.add(base if name == "tests" else f"{base}::{name}")
    for path in sorted(found):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
