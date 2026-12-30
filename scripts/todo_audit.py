#!/usr/bin/env python3
"""Audit the roadmap's own rules, mechanically.

Why this exists
---------------

`docs/develop/TODO.md` states its own rule at the top:

    > **本文档只保留未完成的条目。**

That rule is enforced by hand, so it is only as strong as the last editor.
Three classes of drift are invisible to the compiler and to a passing test
suite:

1. **A closed entry stays in the file.** TODO-005 was one: it had been closed
   on 2026-12-16 ("全部闭合，条目暂留作 squash 记录，下次清理时移出") and was
   still sitting in the roadmap a week later.
2. **An anchor link points at a heading that is gone.** The roadmap links
   into itself and into `COMPLETED_NOTES.md`; a renumbering or a removal
   breaks the link, and a broken link in a roadmap is a lost task.
3. **A source comment points at a document that was archived.**
   `src/models/breeze/transformer.rs` pointed at `docs/TODO.md` for a
   consolidation plan -- that file was merged into `docs/develop/TODO.md`
   long ago, and the plan it described was in no file at all.

So the checks are mechanical, and the judgement calls are recorded as a
baseline, the way `scripts/default_audit.py` does for `Default`: a new entry
has to be looked at and written down before the check goes green again.

Usage:
    scripts/todo_audit.py            # print the audit table
    scripts/todo_audit.py --check    # fail when the roadmap drifted
"""
from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
ROADMAP = ROOT / "docs" / "develop" / "TODO.md"
NOTES = ROOT / "docs" / "develop" / "COMPLETED_NOTES.md"

# The directories that hold the documents the roadmap links into. `references/`
# is a checkout of another project and `out/` holds the pull-request bodies,
# neither of which is part of the repository's own documentation.
DOC_ROOTS = ["docs", "tools/oracle"]
SKIP_DIRS = {".git", "target", "node_modules", ".venv", "references", "out"}


def is_skipped(path: pathlib.Path) -> bool:
    """Whether a path is outside the repository's own files.

    `models/` is skipped **by its position, not by its name**: the directory at
    the repository root holds the checkpoints (gigabytes), while `src/models/`
    is the model code and has to be audited. Skipping by name would skip the
    code too -- and `src/models/breeze/transformer.rs` is exactly where the
    dead pointer was.
    """
    parts = path.relative_to(ROOT).parts
    if SKIP_DIRS & set(parts):
        return True
    return parts and parts[0] == "models"

# An entry that says any of these has told the reader it is finished. TODO-005
# said three of them at once.
CLOSED_MARKERS = [
    "全部闭合",
    "本条闭合",
    "本条结案",
    "条目暂留作 squash 记录",
    "下次清理时移出",
]

# A checklist item that is ticked but whose body still says there is work left
# is the same drift in the priority lists: the tick says "done", the text says
# "not done". The reader has to open it to find out which one is wrong.
OPEN_MARKERS = ["待做", "下一步", "未完成", "还剩", "剩余", "要做什么", "❌"]

# The ticked items that are allowed to carry open work, with the reason. Each
# one is a measurement inside a chain that is still being worked on, so its
# follow-ups belong to that chain rather than to a separate entry.
#
# It is empty since 2026-12-28: the two entries that used to be here (the
# mixer's RMS-norm barriers and the mixer's low-rank/inject projections) are
# gone from the roadmap — their follow-ups were folded into the entries that
# took them over (the GDN's shared quantization, the GPU timestamps and the
# stage accounting), so a ticked item no longer describes work that is left.
FINISHED_WITH_OPEN_WORK_BASELINE = [
]

# Source files that point at a document which no longer exists. The legacy
# `docs/TODO.md` was merged into `docs/develop/TODO.md`; a pointer to the old
# path is a pointer to nothing.
DEAD_DOC_POINTER_BASELINE = [
    # `src/models/breeze/transformer.rs` pointed at `docs/TODO.md` for a
    # consolidation plan. The file is gone and the plan was in no file; the
    # comment now names the three remaining `load_weight` variants instead.
]


def github_anchor(heading: str) -> str:
    """The anchor GitHub gives a heading.

    Lowercase, punctuation dropped, every space turned into one hyphen.
    A CJK heading keeps its characters: they are word characters.
    """
    text = heading.strip().lower()
    text = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE)
    return text.replace(" ", "-")


def document_anchors(path: pathlib.Path) -> set[str]:
    """Every anchor the document's headings produce."""
    anchors: set[str] = set()
    seen: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^#{1,6}\s+(.*)$", line)
        if not match:
            continue
        title = match.group(1).strip()
        # Inline code and emphasis are punctuation as far as the anchor goes.
        base = github_anchor(title)
        count = seen.get(base, 0)
        seen[base] = count + 1
        anchors.add(base if count == 0 else f"{base}-{count}")
    return anchors


def markdown_files() -> list[pathlib.Path]:
    files: list[pathlib.Path] = []
    for root in DOC_ROOTS:
        base = ROOT / root
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.md")):
            if is_skipped(path):
                continue
            files.append(path)
    return files


def roadmap_entries(text: str) -> list[tuple[str, str, str]]:
    """(number, title, body) for every `### TODO-NNN` entry in the roadmap."""
    lines = text.splitlines()
    starts = [
        (index, match.group(1), match.group(2))
        for index, line in enumerate(lines)
        if (match := re.match(r"^### (TODO-[0-9A-Za-z_-]+):\s*(.*)$", line))
    ]
    entries = []
    for position, (index, number, title) in enumerate(starts):
        end = starts[position + 1][0] if position + 1 < len(starts) else len(lines)
        entries.append((number, title, "\n".join(lines[index:end])))
    return entries


def checklist_items(text: str) -> list[tuple[str, str]]:
    """(ticked, title) for every checklist item in the roadmap."""
    items = []
    lines = text.splitlines()
    starts = [
        (index, match.group(1) == "x", match.group(2))
        for index, line in enumerate(lines)
        if (match := re.match(r"^- \[([ x])\]\s+\*\*(.*?)\*\*", line))
    ]
    for position, (index, ticked, title) in enumerate(starts):
        end = starts[position + 1][0] if position + 1 < len(starts) else len(lines)
        body = "\n".join(lines[index:end])
        items.append((ticked, title, body))
    return items


def check_anchor_links() -> list[str]:
    """Every `#anchor` link has to point at a heading that exists."""
    problems: list[str] = []
    for path in markdown_files():
        text = path.read_text(encoding="utf-8")
        own = document_anchors(path)
        for match in re.finditer(r"\]\(([^)\s]*)(#[^)\s]+)\)", text):
            target, anchor = match.group(1), match.group(2)[1:]
            if not target:
                resolved = own
                where = path
            else:
                where = (path.parent / target).resolve()
                if not where.is_file():
                    # A link to a file that is not there is not an anchor
                    # problem; the file check below looks at the source tree.
                    continue
                resolved = document_anchors(where)
            if anchor not in resolved:
                problems.append(
                    f"{path.relative_to(ROOT)}: link to #{anchor} has no heading"
                )
    return problems


def check_closed_entries(text: str) -> list[str]:
    """A closed entry must not sit in the roadmap."""
    problems = []
    for number, title, body in roadmap_entries(text):
        for marker in CLOSED_MARKERS:
            if marker in body:
                problems.append(
                    f"{number}: says {marker!r} but is still in the roadmap"
                )
                break
    return problems


def check_duplicate_numbers(text: str) -> list[str]:
    """Two entries cannot share a number: the anchor would be ambiguous."""
    problems = []
    seen: dict[str, int] = {}
    for number, _, _ in roadmap_entries(text):
        seen[number] = seen.get(number, 0) + 1
    for number, count in sorted(seen.items()):
        if count > 1:
            problems.append(f"{number}: {count} entries share this number")
    return problems


def check_finished_items(text: str) -> list[str]:
    """A ticked item must not still describe work that is left."""
    problems = []
    for ticked, title, body in checklist_items(text):
        if not ticked:
            continue
        if any(title.startswith(entry) for entry in FINISHED_WITH_OPEN_WORK_BASELINE):
            continue
        for marker in OPEN_MARKERS:
            if marker in body:
                problems.append(
                    f"ticked item still says {marker!r}: {title[:60]}"
                )
                break
    return problems


def check_dead_doc_pointers() -> list[str]:
    """No source file may point at a document that was archived."""
    problems = []
    for base in ("src", "tools", "examples"):
        directory = ROOT / base
        if not directory.is_dir():
            continue
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or path.suffix not in (".rs", ".py", ".sh", ".md"):
                continue
            if is_skipped(path):
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for number, line in enumerate(text.splitlines(), start=1):
                if "docs/TODO.md" not in line:
                    continue
                if "archived" in line or "归档" in line:
                    continue
                problems.append(
                    f"{path.relative_to(ROOT)}:{number}: points at the archived docs/TODO.md"
                )
    return problems


def main(argv: list[str]) -> int:
    check = "--check" in argv
    text = ROADMAP.read_text(encoding="utf-8")
    entries = roadmap_entries(text)

    print(f"roadmap: {ROADMAP.relative_to(ROOT)}")
    print(f"  entries            {len(entries)}")
    print(f"  checklist items    {len(checklist_items(text))}")
    print(f"  documents scanned  {len(markdown_files())}")

    problems: list[str] = []
    problems += check_anchor_links()
    problems += check_closed_entries(text)
    problems += check_duplicate_numbers(text)
    problems += check_finished_items(text)
    problems += check_dead_doc_pointers()

    if problems:
        print()
        print("drift:")
        for problem in problems:
            print(f"  - {problem}")
        if check:
            print()
            print("the roadmap drifted from its own rules")
            return 1
        return 0

    print("  no drift")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
