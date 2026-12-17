"""Check token IDs, text, backend evidence and JEV scores from validate.py."""
import argparse
import json
from pathlib import Path
import re

FORMATS = "bf16 f16 f32 q8_0 q4_0 q4_1 q4_k q5_k q6_k q4_k_m".split()
KINDS = ("text", "image", "audio", "video")


def load(path):
    return json.loads(path.read_text())


def check(directory, ref):
    rows = load(directory / "results.json")
    compute = directory.name.rsplit("-", 1)[1]
    devices = set()
    errors = []
    status = []
    http_log = (directory / "http.log").read_text()
    for route in ("cli-chat", "http-chat", "http-stream", "cli-jev", "http-jev"):
        result = ""
        for kind in KINDS:
            key = f"{route}-{kind}"
            row = rows.get(key)
            if row is None:
                result += "-"
                continue
            try:
                if "error" in row:
                    raise ValueError(row["error"][:250])
                if route.startswith("cli"):
                    backend = set(row["backend"])
                    if "Vulkan" in backend and not row["submissions"]:
                        raise ValueError("no device submissions")
                else:
                    backend = set(row.get("backend", re.findall(r"decoder backend=(\w+)", http_log)))
                if not backend or (compute != "auto" and backend != {compute.capitalize()}):
                    raise ValueError(f"unexpected backend {backend}")
                devices.update(backend)
                if route.endswith("jev"):
                    if route == "http-jev":
                        expected = rows[f"cli-jev-{kind}"]["output"]["probabilities"]
                        actual = row["output"]["results"][0]["probabilities"]
                        delta = max(abs(expected[k] - actual[k]) for k in ("A", "B"))
                        if not delta <= 1e-4:
                            raise ValueError(f"JEV delta {delta}")
                    else:
                        probs = row["output"]["probabilities"]
                        if set(probs) != {"A", "B"} or not abs(sum(probs.values()) - 1.) < 1e-5:
                            raise ValueError("invalid choice distribution")
                else:
                    if route == "cli-chat":
                        if row["input"] != ref[kind]["input"]:
                            raise ValueError("input tokens differ")
                        if row["ids"] != ref[kind]["ids"]:
                            raise ValueError(f'got {row["ids"]}, expected {ref[kind]["ids"]}')
                    if row["output"] != ref[kind]["text"].replace("<|im_end|>", ""):
                        raise ValueError(f'unexpected reply {row["output"]!r}')
                result += "Y"
            except (KeyError, ValueError, TypeError, IndexError) as e:
                errors.append(f"{directory.name} {key}: {e}")
                result += "X"
        status.append(result)
    for kind in KINDS:
        cli_key, http_key = (f"{where}-grouped-{kind}" for where in ("cli", "http"))
        if cli_key not in rows and http_key not in rows:
            continue
        try:
            left = rows[cli_key]["output"]["groups"][0]
            right = rows[http_key]["output"]["results"][0]["groups"][0]
            delta = max(abs(left["probabilities"][k] - right["probabilities"][k]) for k in ("A", "B"))
            if left["choice"] != right["choice"] or not delta <= 1e-4:
                raise ValueError(f"grouped choice or probabilities differ, delta={delta}")
        except (KeyError, ValueError, TypeError, IndexError) as e:
            errors.append(f"{directory.name} grouped-{kind}: {e}")
    return sorted(devices), status, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oracle", type=Path)
    parser.add_argument("measure", type=Path)
    parser.add_argument("--require-all", action="store_true")
    args = parser.parse_args()
    failures = []
    checked = 0
    for fmt in FORMATS:
        path = args.oracle / (f"edgeinstant-{fmt}.json" if fmt.startswith("q") else "source.json")
        for compute in ("cpu", "auto", "vulkan"):
            directory = args.measure / f"edgeinstant-{fmt}-{compute}"
            if (directory / "results.json").is_file() and path.is_file():
                backend, status, errors = check(directory, load(path))
                failures.extend(errors)
                checked += "".join(status).count("Y")
            else:
                if (directory / "results.json").is_file():
                    failures.append(f"missing reference {path.name} for {directory.name}")
                backend, status = [], ["----"] * 5
            if args.require_all and "-" in "".join(status):
                failures.append(f"missing cells for {directory.name}")
            print("|", fmt, "|", compute, "|", "+".join(backend) or "-", "|", " | ".join(status), "|")
    if not checked:
        failures.append("no completed cells")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
