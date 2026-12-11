"""Check text and image JEV against the pinned graph and each Rust entry point."""

import argparse
import base64
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from reference import load_native_weights
from verify import backend_evidence, backend_evidence_since, check_backend, request

SYSTEM = ("Answer the question using the supplied context and candidate answers. "
          "Select the single best answer. Reply with only its letter label.")
CASES = {
    "text": ("An apple is red.", "What color is the apple?", ["red", "blue"]),
    "image": ("", "What amount is printed next to Total?", ["$42.50", "$24.05"]),
}


def reference(model, processor, case, image):
    context, question, options = CASES[case]
    content = [] if image is None else [{"type": "image", "image": image}]
    candidates = ",".join(f'"{label}": {json.dumps(option)}' for label, option in zip("AB", options))
    content.append({"type": "text", "text": '{"context": ' + json.dumps(context)
                    + ', "question": ' + json.dumps(question) + ', "candidates": {' + candidates + '}}'})
    messages = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": content}]
    inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                           return_dict=True, return_tensors="pt")
    ids = [processor.tokenizer.encode(label, add_special_tokens=False) for label in "AB"]
    assert all(len(i) == 1 for i in ids)
    with torch.inference_mode():
        logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1, [i[0] for i in ids]]
        return dict(zip("AB", logits.softmax(dim=0).tolist()))


def verify(args, compute, wanted):
    args.output.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = ["--model", str(args.model), "--compute", compute, "--threads", str(args.threads)]
    env = dict(os.environ, RMI_COMPUTE_TRACE="1")
    for var in ("RMI_PARITY_TRACE", "RMI_PARITY_FILTER"):
        env.pop(var, None)
    log_path = args.output / f"jev-{compute}.server.stderr"
    with log_path.open("w") as log, subprocess.Popen(
        [str(args.server), *command, "--host", "127.0.0.1", "--port", str(port)],
        stdout=log, stderr=log, env=env,
    ) as server:
        try:
            for _ in range(1200):
                if server.poll() is not None:
                    raise RuntimeError(f"server exited with {server.returncode}, see {log_path}")
                try:
                    with urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as response:
                        assert response.read() == b"ok"
                    break
                except URLError:
                    time.sleep(0.1)
            else:
                raise TimeoutError("server startup")
            report = {}
            for case, (context, question, options) in CASES.items():
                flags = ["--jev", "--jev-context", context, "--jev-question", question, "--jev-output", "json"]
                for option in options:
                    flags.extend(["--jev-option", option])
                body = {"context": context, "questions": [{"text": question, "options": options}]}
                route = "/v1/jev/score"
                if case == "image":
                    flags.extend(["--image", str(args.image)])
                    body["image_url"] = "data:image/png;base64," + base64.b64encode(args.image.read_bytes()).decode()
                    route = "/v1/jev/image"
                cli_log = args.output / f"jev-{compute}.{case}.cli.stderr"
                with cli_log.open("w") as log:
                    response = subprocess.check_output([str(args.cli), *command, *flags], stderr=log, env=env, timeout=600)
                cli = json.loads(response)
                offset = log_path.stat().st_size
                with request(port, route, body) as response:
                    http = json.load(response)["results"][0]
                assert cli["choice"] == http["choice"] == max(wanted[case], key=wanted[case].get)
                error_cli = max(abs(cli["probabilities"][k] - wanted[case][k]) for k in "AB")
                error_http = max(abs(http["probabilities"][k] - wanted[case][k]) for k in "AB")
                assert max(error_cli, error_http) <= 1e-4, (compute, case, error_cli, error_http)
                np.testing.assert_allclose(list(cli["probabilities"].values()),
                                           list(http["probabilities"].values()), atol=1e-6, rtol=0)
                report[case] = {"reference": wanted[case], "cli": cli["probabilities"], "http": http["probabilities"],
                                "choice": cli["choice"], "max_abs": max(error_cli, error_http),
                                "cli_backend": backend_evidence(cli_log.read_text()),
                                "http_backend": backend_evidence_since(log_path, offset)}
                for frontend in ("cli_backend", "http_backend"):
                    check_backend(report[case][frontend], compute, device=args.device and compute == "auto",
                                  image=case == "image", decode_steps=0, readback="logits")
            report["http_backend"] = backend_evidence(log_path.read_text())
            return report
        finally:
            server.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cli", type=Path, default=Path("target/release-fast/rust-model-inference"))
    parser.add_argument("--server", type=Path, default=Path("target/release-fast/rust-model-server"))
    parser.add_argument("--compute", nargs="+", choices=("cpu", "auto", "vulkan"), default=["cpu"])
    parser.add_argument("--device", action="store_true", help="require actual Vulkan execution in Auto")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    processor = AutoProcessor.from_pretrained(args.original, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.original, dtype=torch.float32, attn_implementation="eager", local_files_only=True,
    ).eval()
    # F32 and BF16 GGUF preserve the official source exactly. The other
    # formats use the independent GGUF parameter decode before scoring.
    if args.model.is_file():
        load_native_weights(model, args.model)
    image = Image.open(args.image).convert("RGB")
    wanted = {case: reference(model, processor, case, image if case == "image" else None) for case in CASES}
    del model
    for compute in args.compute:
        report = verify(args, compute, wanted)
        (args.output / f"jev-{compute}.json").write_text(json.dumps(report, indent=2) + "\n")
        print(compute, json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
