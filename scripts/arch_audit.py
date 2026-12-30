#!/usr/bin/env python3
"""Reconcile the architecture registry in the docs against the code.

The engine recognises `general.architecture` strings. Three hand-written
lists used to describe that set and **none of them matched the code**:

* `docs/develop/ARCHITECTURE.md` §4 listed 17 names, three of which
  (`gemma4` / `spark2_5` / `dreamx`) are not in the loader's allowlist at
  all, while the allowlist itself had grown to 46 entries;
* `docs/develop/SUPPORTED_MODELS.md` carried a second list of 34 names that
  disagreed with the first one on 17 architectures;
* `docs/develop/VULKAN.md` listed 9 architectures with a vision path while
  `ComputePolicy::supports_vision` allows 11 -- it was missing
  `edgeinstant` and `qwen4exp`, i.e. it said two architectures that *do*
  take images would be rejected.

A list in a document is a list nobody checks. This script is the check.

What it verifies:

1. the **loader bucket** in `ARCHITECTURE.md` §4.1 is exactly the allowlist
   in `src/core/loader.rs` (both directions);
2. the **dedicated bucket** in §4.2 holds only architectures the code
   actually mentions, and does not overlap the loader bucket;
3. `SUPPORTED_MODELS.md` does **not** keep its own copy of the registry --
   it points at §4 instead. A duplicated list is a list that rots;
4. the "has a vision path" row in `VULKAN.md` is exactly
   `ComputePolicy::supports_vision`.

The census rules live here, in the script, rather than in a hand-written
`grep` line in the document: a `grep` command and the rule it stands for
drift apart the moment either one changes.

Usage:
    scripts/arch_audit.py            # print the census
    scripts/arch_audit.py --check    # fail if the documents disagree
"""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
ARCHITECTURE = ROOT / "docs" / "develop" / "ARCHITECTURE.md"
SUPPORTED = ROOT / "docs" / "develop" / "SUPPORTED_MODELS.md"
VULKAN = ROOT / "docs" / "develop" / "VULKAN.md"
LOADER = ROOT / "src" / "core" / "loader.rs"
COMPUTE = ROOT / "src" / "compute" / "mod.rs"
SOURCE_DIR = ROOT / "src"

# The headings the two buckets live under. The script looks the tables up by
# these headings, so moving a table around is fine but renaming a heading
# needs the constant changed here too.
LOADER_SECTION = "### 4.1 loader 桶：通用加载器接受的主模型 arch"
DEDICATED_SECTION = "### 4.2 专用桶：走专用加载路径的主模型 arch"

# The sentence `SUPPORTED_MODELS.md` used to carry its own list with. It is
# the marker of the duplication this script exists to prevent.
DUPLICATED_LIST_MARKER = "主模型代码当前认识这些 architecture："


def _matches_arms(text: str, function: str, argument: str) -> list[str]:
    """The string literals of `matches!(argument, "a" | "b" | ...)`."""
    pattern = re.compile(
        r"fn\s+" + re.escape(function) + r"\s*\([^)]*\)\s*->\s*bool\s*\{\s*"
        r"matches!\(\s*" + re.escape(argument) + r"\s*,\s*(.*?)\s*\)\s*\}",
        re.S,
    )
    match = pattern.search(text)
    if match is None:
        raise SystemExit(
            f"::error::cannot find `fn {function}` with a `matches!` over "
            f"`{argument}` -- the code moved and this script has to follow"
        )
    return re.findall(r'"([^"]+)"', match.group(1))


def loader_allowlist() -> list[str]:
    """`src/core/loader.rs`: the architectures the generic loader accepts."""
    text = LOADER.read_text(encoding="utf-8")
    pattern = re.compile(r"if\s*!matches!\(\s*prefix\s*,\s*(.*?)\s*\)\s*\{", re.S)
    match = pattern.search(text)
    if match is None:
        raise SystemExit(
            "::error::cannot find the loader's `matches!(prefix, ...)` allowlist "
            "-- the code moved and this script has to follow"
        )
    return re.findall(r'"([^"]+)"', match.group(1))


def vision_allowlist() -> list[str]:
    """`ComputePolicy::supports_vision`: the architectures that take images."""
    return _matches_arms(
        COMPUTE.read_text(encoding="utf-8"), "supports_vision", "arch"
    )


def _section_table(text: str, heading: str) -> list[list[str]]:
    """The first markdown table below `heading`, as a list of cell lists."""
    lines = text.splitlines()
    start = None
    for index, line in enumerate(lines):
        if line.strip() == heading:
            start = index
            break
    if start is None:
        raise SystemExit(
            f"::error::{ARCHITECTURE.name} has no section `{heading}` -- "
            "the script has to follow the document"
        )
    rows: list[list[str]] = []
    for line in lines[start + 1 :]:
        stripped = line.strip()
        if not stripped.startswith("|"):
            if rows:
                break
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if all(set(cell) <= set("-: ") for cell in cells):
            continue
        rows.append(cells)
    if not rows:
        raise SystemExit(
            f"::error::the section `{heading}` has no table -- "
            "the script has to follow the document"
        )
    return rows


def _arches_in_row(cells: list[str]) -> list[str]:
    """The architecture names a table row mentions, in order."""
    return re.findall(r"`([^`]+)`", cells[0])


def registry_buckets() -> dict[str, list[str]]:
    """The two registered buckets, as the document lists them."""
    text = ARCHITECTURE.read_text(encoding="utf-8")
    loader_rows = _section_table(text, LOADER_SECTION)
    dedicated_rows = _section_table(text, DEDICATED_SECTION)
    loader: list[str] = []
    for cells in loader_rows[1:]:
        loader += _arches_in_row(cells)
    dedicated: list[str] = []
    for cells in dedicated_rows[1:]:
        dedicated += _arches_in_row(cells)
    return {"loader": loader, "dedicated": dedicated}


def vision_row_arches() -> list[str]:
    """The architectures `VULKAN.md` claims have a vision path."""
    for line in VULKAN.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("|") and "有视觉路径" in stripped:
            return re.findall(r"`([^`]+)`", stripped)
    raise SystemExit(
        "::error::VULKAN.md has no '有视觉路径' row -- the script has to follow "
        "the document"
    )


def source_arch_literals() -> set[str]:
    """Every string literal in `src/` that looks like an architecture name."""
    found: set[str] = set()
    for path in SOURCE_DIR.rglob("*.rs"):
        text = path.read_text(encoding="utf-8", errors="replace")
        for match in re.finditer(r'"([a-z0-9][a-z0-9_\-]{1,30})"', text):
            found.add(match.group(1))
    return found


def main() -> int:
    loader = loader_allowlist()
    vision = vision_allowlist()
    buckets = registry_buckets()
    literals = source_arch_literals()

    if "--check" in sys.argv:
        failed = False

        registered_loader = buckets["loader"]
        missing = sorted(set(loader) - set(registered_loader))
        stale = sorted(set(registered_loader) - set(loader))
        if missing or stale:
            failed = True
            print(
                "::error::the loader bucket in ARCHITECTURE.md is not the "
                "loader allowlist in src/core/loader.rs"
            )
            for name in missing:
                print(f"  + {name}  (the code accepts it; the table misses it)")
            for name in stale:
                print(f"  - {name}  (the table lists it; the code rejects it)")

        overlap = sorted(set(buckets["loader"]) & set(buckets["dedicated"]))
        if overlap:
            failed = True
            print(
                "::error::an architecture is in both buckets of the registry; "
                "one architecture belongs to one bucket"
            )
            for name in overlap:
                print(f"  ! {name}")

        unknown = sorted(
            name for name in buckets["dedicated"] if name not in literals
        )
        if unknown:
            failed = True
            print(
                "::error::the dedicated bucket names architectures that no "
                "source file mentions; a typo there is a model that cannot load"
            )
            for name in unknown:
                print(f"  ? {name}")

        duplicated = DUPLICATED_LIST_MARKER in SUPPORTED.read_text(encoding="utf-8")
        if duplicated:
            failed = True
            print(
                "::error::SUPPORTED_MODELS.md keeps its own copy of the "
                "architecture registry; point it at ARCHITECTURE.md §4 instead "
                "(a duplicated list is a list that rots)"
            )
        elif "ARCHITECTURE.md" not in SUPPORTED.read_text(encoding="utf-8"):
            failed = True
            print(
                "::error::SUPPORTED_MODELS.md no longer points at the registry "
                "in ARCHITECTURE.md"
            )

        documented = vision_row_arches()
        if set(documented) != set(vision):
            failed = True
            print(
                "::error::the '有视觉路径' row in VULKAN.md is not "
                "ComputePolicy::supports_vision"
            )
            for name in sorted(set(vision) - set(documented)):
                print(f"  + {name}  (the code allows images; the row misses it)")
            for name in sorted(set(documented) - set(vision)):
                print(f"  - {name}  (the row claims it; the code rejects images)")

        if failed:
            print(
                "::error::the registry lives in docs/develop/ARCHITECTURE.md §4 "
                "and is checked by scripts/arch_audit.py"
            )
            return 1
        print(
            f"the architecture registry matches the code "
            f"({len(loader)} loader + {len(buckets['dedicated'])} dedicated "
            f"+ {len(vision)} with a vision path)"
        )
        return 0

    print(f"loader allowlist: {len(loader)} architectures")
    for name in sorted(loader):
        mark = " " if name in buckets["loader"] else "!"
        print(f"{mark} {name}")
    print(f"\ndedicated bucket: {len(buckets['dedicated'])} architectures")
    for name in sorted(buckets["dedicated"]):
        mark = " " if name in literals else "?"
        print(f"{mark} {name}")
    print(f"\nvision path: {len(vision)} architectures")
    for name in sorted(vision):
        mark = " " if name in vision_row_arches() else "!"
        print(f"{mark} {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
