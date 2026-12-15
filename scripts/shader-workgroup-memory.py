#!/usr/bin/env python3
"""Print the workgroup memory each SPIR-V module declares.

The host refuses an operator whose shader the device cannot hold, so the
number the host compares against the device's limit has to be the shader's
own. `spirv-dis` shows the workgroup variables and their types; this adds
them up.

Usage:
    python3 scripts/shader-workgroup-memory.py shaders/bin/attention_online.spv

One line per module: the bytes, a tab, and the path.
"""
import re
import subprocess
import sys


def module_shared_bytes(path):
    """The bytes of workgroup memory a SPIR-V module declares."""
    dis = subprocess.run(
        ["spirv-dis", path], capture_output=True, text=True, check=True
    ).stdout

    types = {}
    pointers = {}
    constants = {}
    workgroup = []

    for line in dis.splitlines():
        line = line.strip()
        match = re.match(r"^(%\S+) = OpTypeArray (%\S+) (%\S+)$", line)
        if match:
            types[match.group(1)] = ("array", match.group(2), match.group(3))
            continue
        match = re.match(r"^(%\S+) = OpTypeRuntimeArray (%\S+)$", line)
        if match:
            types[match.group(1)] = ("runtime_array", match.group(2))
            continue
        match = re.match(r"^(%\S+) = OpTypePointer \w+ (%\S+)$", line)
        if match:
            pointers[match.group(1)] = match.group(2)
            continue
        match = re.match(r"^(%\S+) = OpTypeFloat (\d+)$", line)
        if match:
            types[match.group(1)] = ("float", int(match.group(2)))
            continue
        match = re.match(r"^(%\S+) = OpTypeInt (\d+) \d+$", line)
        if match:
            # `OpTypeInt <width> <signedness>`: the width is the first.
            types[match.group(1)] = ("int", int(match.group(2)))
            continue
        match = re.match(r"^(%\S+) = OpTypeVector (%\S+) (\d+)$", line)
        if match:
            types[match.group(1)] = ("vector", match.group(2), int(match.group(3)))
            continue
        match = re.match(r"^(%\S+) = OpConstant %\w+ (\d+)$", line)
        if match:
            constants[match.group(1)] = int(match.group(2))
            continue
        match = re.match(r"^(%\S+) = OpVariable (%\S+) Workgroup$", line)
        if match:
            workgroup.append(match.group(2))

    def size(type_id, depth=0):
        if depth > 8 or type_id not in types:
            return 0
        entry = types[type_id]
        if entry[0] == "float":
            return entry[1] // 8
        if entry[0] == "int":
            return entry[1] // 8
        if entry[0] == "vector":
            return size(entry[1], depth + 1) * entry[2]
        if entry[0] == "array":
            return size(entry[1], depth + 1) * constants.get(entry[2], 0)
        if entry[0] == "runtime_array":
            return size(entry[1], depth + 1)
        return 0

    return sum(size(pointers.get(pointer, "")) for pointer in workgroup)


def main(argv):
    if len(argv) < 2:
        print("usage: shader-workgroup-memory.py <module.spv>...", file=sys.stderr)
        return 2
    for path in argv[1:]:
        print(f"{module_shared_bytes(path)}\t{path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
