#!/usr/bin/env python3
"""Audit what merging `main` into an old branch silently dropped.

Why this exists
---------------
`git` merges text, not meaning. When a branch has been behind `main` for a
long time, three classes of loss survive a merge that reports no conflict --
all three were seen while merging `codex/search-asr` (docs/develop/TODO.md,
TODO-120):

1. **A table lost a row.** Architecture names are string literals spread over
   several files (`src/main.rs`'s `dispatch_audio_arch`, the server's backend
   selection, `docs/develop/SUPPORTED_MODELS.md`'s architecture column). `main`
   adds an architecture in one place; the old branch's copy of the other tables
   does not grow by itself, so after the merge the branch answers "unsupported"
   for an architecture `main` supports.
2. **A test disappeared.** Two same-named tests land in one conflict block and
   only one side is kept, so `main`'s coverage is gone without a word.
3. **A test lost its attribute.** Both sides of a conflict block share the
   `#[test]` in the common prefix, so one of the two functions ends up without
   it: the code compiles, the test never runs, and nothing says so.

None of the three is a conflict git can see, and none of them is caught by the
compiler or by a passing suite (a test that is not a test passes).

What it checks
--------------
For every file that differs from the base ref:

* every architecture name the base mentions in a watched file is still
  mentioned there;
* every function the base marks `#[test]` still exists **and** still carries a
  test attribute.

A deliberate drop is recorded in `ALLOWED_DROPS` with its reason, the way the
other audits keep their baselines.

Usage:
    scripts/merge_drift_audit.py                 # print the audit table
    scripts/merge_drift_audit.py --check         # fail when something was dropped
    scripts/merge_drift_audit.py --base <ref>    # compare against another ref
"""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_BASE = "origin/main"

# The files whose architecture names are read as one table. An architecture
# `main` supports has to stay supported in all of them.
WATCHED_ARCH_FILES = [
    "src/main.rs",
    "src/app/server/mod.rs",
    "src/models/qwen3/asr/mel_encoder.rs",
    "docs/develop/SUPPORTED_MODELS.md",
]

# Where the architecture names come from: `dispatch_audio_arch`'s match arms
# (the CLI's `--audio` routing) and the architecture column of the supported
# models table. Both are read from the **base**, so an architecture `main`
# added is one this check asks for.
DISPATCH_AUDIO_ARCH = "src/main.rs"
SUPPORTED_MODELS = "docs/develop/SUPPORTED_MODELS.md"

# Deliberate drops, each with its reason. An entry whose drop no longer
# happens is reported as stale, so the baseline cannot rot either.
ALLOWED_DROPS: list[tuple[str, str, str, str]] = [
    # (kind, path, name, reason)
]

TEST_ATTRIBUTES = ("#[test]", "#[tokio::test]")

FN_RE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)")
ATTR_LINE_RE = re.compile(r"^\s*(?:#\[[^\]]*\]|//[^\n]*)$")
STRING_RE = re.compile(r'"([a-z][a-z0-9_]*)"')
BACKTICK_RE = re.compile(r"`([a-z][a-z0-9_]*)`")


def git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"git {' '.join(args)} failed")
    return result.stdout


def base_text(base: str, path: str) -> str | None:
    """The file as it is in `base`, or `None` when it does not exist there."""
    result = subprocess.run(
        ["git", "show", f"{base}:{path}"], cwd=ROOT, capture_output=True, text=True
    )
    return result.stdout if result.returncode == 0 else None


def worktree_text(path: str) -> str | None:
    file = ROOT / path
    return file.read_text(encoding="utf-8") if file.is_file() else None


def changed_files(base: str) -> list[str]:
    """The tracked files that differ from `base`, plus untracked ones."""
    tracked = git("diff", "--name-only", base, "--").split()
    untracked = git("ls-files", "--others", "--exclude-standard").split()
    return sorted({path for path in tracked + untracked if path})


def dispatch_arch_names(text: str) -> set[str]:
    """The architecture names `dispatch_audio_arch` routes."""
    start = text.find("fn dispatch_audio_arch")
    if start < 0:
        return set()
    end = text.find("\n}\n", start)
    body = text[start : end if end > 0 else len(text)]
    return set(STRING_RE.findall(body))


def supported_model_arch_names(text: str) -> set[str]:
    """The architecture column of the supported models table."""
    names: set[str] = set()
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        columns = [column.strip() for column in line.strip().strip("|").split("|")]
        if len(columns) < 2:
            continue
        names.update(BACKTICK_RE.findall(columns[1]))
    return names


def arch_names(base: str) -> set[str]:
    dispatch = base_text(base, DISPATCH_AUDIO_ARCH)
    models = base_text(base, SUPPORTED_MODELS)
    names = set()
    if dispatch is not None:
        names |= dispatch_arch_names(dispatch)
    if models is not None:
        names |= supported_model_arch_names(models)
    return names


def mentions(path: str, text: str, name: str) -> bool:
    if path.endswith(".rs"):
        return f'"{name}"' in text
    return f"`{name}`" in text


def tested_functions(text: str) -> dict[str, bool]:
    """Every function in `text`, mapped to whether its attributes mark it a test."""
    lines = text.splitlines()
    found: dict[str, bool] = {}
    for index, line in enumerate(lines):
        match = FN_RE.match(line)
        if not match:
            continue
        attributes: list[str] = []
        cursor = index - 1
        while cursor >= 0 and ATTR_LINE_RE.match(lines[cursor]):
            attributes.append(lines[cursor].strip())
            cursor -= 1
        name = match.group(1)
        # A name can appear twice in one file (two modules); it counts as a
        # test when any of its occurrences is marked as one.
        found[name] = found.get(name, False) or any(
            attr in TEST_ATTRIBUTES for attr in attributes
        )
    return found


def main() -> int:
    base = DEFAULT_BASE
    if "--base" in sys.argv:
        base = sys.argv[sys.argv.index("--base") + 1]

    names = arch_names(base)
    files = changed_files(base)
    print(f"base ref: {base}")
    print(f"architecture names in the base: {len(names)}")
    print(f"files that differ from the base: {len(files)}")

    allowed = {(kind, path, name) for kind, path, name, _ in ALLOWED_DROPS}
    used: set[tuple[str, str, str]] = set()
    problems: list[str] = []

    # 1. Architecture tables.
    arch_drops = 0
    for path in WATCHED_ARCH_FILES:
        base_content = base_text(base, path)
        current = worktree_text(path)
        if base_content is None or current is None:
            continue
        for name in sorted(names):
            if not mentions(path, base_content, name):
                continue
            if mentions(path, current, name):
                continue
            key = ("architecture", path, name)
            if key in allowed:
                used.add(key)
                continue
            arch_drops += 1
            problems.append(f"{path}: architecture {name!r} is in {base} but not here")
    print(f"architecture drops: {arch_drops}")

    # 2. Tests: a function the base marks `#[test]` has to still be a test.
    test_drops = 0
    for path in files:
        if not path.endswith(".rs"):
            continue
        base_content = base_text(base, path)
        if base_content is None:
            continue
        current = worktree_text(path)
        base_tests = {name for name, is_test in tested_functions(base_content).items() if is_test}
        if not base_tests:
            continue
        current_tests = tested_functions(current) if current is not None else {}
        for name in sorted(base_tests):
            if current_tests.get(name):
                continue
            key = ("test", path, name)
            if key in allowed:
                used.add(key)
                continue
            test_drops += 1
            if current is None:
                problems.append(f"{path}: deleted, taking the test {name} with it")
            elif name in current_tests:
                problems.append(f"{path}: {name} is no longer marked as a test")
            else:
                problems.append(f"{path}: the test {name} is gone")
    print(f"test drops: {test_drops}")

    stale = allowed - used
    for kind, path, name in sorted(stale):
        problems.append(f"baseline entry is stale: {kind} {path} {name}")

    for problem in problems:
        print(f"  {problem}")

    if "--check" not in sys.argv:
        return 0
    if problems:
        for problem in problems:
            print(f"::error::{problem}")
        return 1
    print("the branch dropped no architecture and no test")
    return 0


if __name__ == "__main__":
    sys.exit(main())
