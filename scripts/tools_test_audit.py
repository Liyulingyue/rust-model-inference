#!/usr/bin/env python3
"""Reconcile the `tools/` test list in the CI script against the tree.

`scripts/ci-python-suite.sh` runs the Python tests under `tools/`. It names
them explicitly, because the three groups import each other differently (see
that script's header). But an explicit list is a list nobody checks: a new
test file under `tools/` is simply never run -- which is how
`tests/inference_parity.rs` rotted, and how the converter tests sat red in a
clean checkout.

This script is the check:

1. every `test_*.py` under `tools/` is covered by **exactly one** of the
   three lists (the pytest **files** list, the pytest **directories** list,
   the unittest **directories** list);
2. no listed file is missing from the tree, and no listed directory holds no
   test file at all;
3. the counts the script's header and `.github/workflows/ci.yml` quote match
   the tree.

The census rules live here, in the script, rather than in a hand-written
`grep` line: a `grep` command and the rule it stands for drift apart the
moment either one changes.

Usage:
    scripts/tools_test_audit.py            # print the census
    scripts/tools_test_audit.py --check    # fail if the list and the tree disagree
"""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
SUITE = ROOT / "scripts" / "ci-python-suite.sh"
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"

# The three lists the CI script keeps, and the heredoc each one lives in.
FILE_LIST = "LIST"
PYTEST_DIR_LIST = "PYTEST_DIRS"
UNITTEST_DIR_LIST = "UNITTEST_DIRS"

# The numbers the script header and the workflow quote. They are checked
# against the tree so the sentence cannot rot: the header used to say "106
# test files, 25 named, 81 never run" long after the tree had moved on.
QUOTED_COUNTS = (
    (
        SUITE,
        r"`tools/` holds \*\*(\d+)\*\* test files and this script\n"
        r"\s*# covers \*\*(\d+)\*\* of them",
    ),
    (
        WORKFLOW,
        r"`tools/` holds (\d+) test files and the script\n"
        r"\s*# covers all (\d+) of them",
    ),
)


def read(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8")


def list_block(text: str, marker: str) -> list[str]:
    """The lines between `done <<'MARKER'` and the matching `MARKER`."""
    start = text.index(f"<<'{marker}'")
    body = text[start + len(f"<<'{marker}'") :]
    end = body.index(marker)
    return [line.strip() for line in body[:end].splitlines() if line.strip()]


def tree_files() -> list[str]:
    """Every test file under `tools/`, as repository-relative paths.

    A virtual environment under `tools/` is not part of the tree: an
    oracle may keep its own `.venv` there (the vibevoice oracle does,
    and its README tells the reader to create one), and the packages
    inside it ship their own `test_*.py` files. Those are the
    dependencies' tests, not this repository's.
    """
    return sorted(
        path.relative_to(ROOT).as_posix()
        for path in TOOLS.rglob("test_*.py")
        if path.is_file() and ".venv" not in path.relative_to(TOOLS).parts
    )


def covered(
    files: list[str],
    pytest_files: list[str],
    pytest_dirs: list[str],
    unittest_dirs: list[str],
) -> dict[str, list[str]]:
    """Which list covers each test file."""
    coverage: dict[str, list[str]] = {name: [] for name in files}
    for listed in pytest_files:
        if listed in coverage:
            coverage[listed].append("pytest file list")
    for directory in pytest_dirs:
        for name in files:
            if name.startswith(f"{directory}/"):
                coverage[name].append(f"pytest dir list ({directory})")
    for directory in unittest_dirs:
        for name in files:
            if name.startswith(f"{directory}/"):
                coverage[name].append(f"unittest dir list ({directory})")
    return coverage


def quoted_counts() -> list[tuple[pathlib.Path, tuple[int, ...] | None]]:
    """The (files, covered) pair each document quotes, if it quotes one."""
    found = []
    for path, pattern in QUOTED_COUNTS:
        match = re.search(pattern, read(path))
        values = tuple(int(value) for value in match.groups()) if match else None
        found.append((path, values))
    return found


def main() -> int:
    suite = read(SUITE)
    pytest_files = list_block(suite, FILE_LIST)
    pytest_dirs = list_block(suite, PYTEST_DIR_LIST)
    unittest_dirs = list_block(suite, UNITTEST_DIR_LIST)

    files = tree_files()
    coverage = covered(files, pytest_files, pytest_dirs, unittest_dirs)

    uncovered = [name for name in files if not coverage[name]]
    doubled = [name for name in files if len(coverage[name]) > 1]
    listed_missing = [name for name in pytest_files if not (ROOT / name).is_file()]
    empty_dirs = [
        directory
        for directory in pytest_dirs + unittest_dirs
        if not any(name.startswith(f"{directory}/") for name in files)
    ]

    covered_count = len(files) - len(uncovered)
    print(f"tools/ test files: {len(files)}")
    print(f"pytest file list: {len(pytest_files)}")
    print(f"pytest dir list: {len(pytest_dirs)}")
    print(f"unittest dir list: {len(unittest_dirs)}")
    print(f"covered: {covered_count}/{len(files)}")

    for label, names in (
        ("uncovered", uncovered),
        ("covered twice", doubled),
        ("listed but missing", listed_missing),
        ("listed directory with no test file", empty_dirs),
    ):
        if names:
            print(f"{label} ({len(names)}):")
            for name in names:
                print(f"  {name}")

    problems: list[str] = []
    if uncovered:
        problems.append(f"{len(uncovered)} test file(s) are never run")
    if doubled:
        problems.append(f"{len(doubled)} test file(s) are run twice")
    if listed_missing:
        problems.append(f"{len(listed_missing)} listed file(s) do not exist")
    if empty_dirs:
        problems.append(f"{len(empty_dirs)} listed directory(ies) hold no test file")

    for path, values in quoted_counts():
        if values is None:
            print(f"{path.relative_to(ROOT)}: no quoted count found")
            problems.append(f"{path.relative_to(ROOT)} quotes no count")
            continue
        print(f"{path.relative_to(ROOT)} quotes {values}")
        if values != (len(files), covered_count):
            problems.append(
                f"{path.relative_to(ROOT)} quotes {values}, the tree has "
                f"({len(files)}, {covered_count})"
            )

    if "--check" not in sys.argv:
        return 0
    for problem in problems:
        print(f"::error::{problem}")
    if problems:
        return 1
    print("every tools/ test file is covered exactly once")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
