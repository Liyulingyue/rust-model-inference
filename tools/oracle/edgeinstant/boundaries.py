"""Smoke-test CLI and HTTP rejection paths with the converted artifacts."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import time
import urllib.error
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bin", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("--port", type=int, default=19655)
    args = parser.parse_args()
    common = ["--model", args.model, "--threads", "4", "--max-context", "128"]
    for options, expect in [
        (["--audio", args.fixtures / "tone.wav"], "--mmproj"),
        (["--image", args.fixtures / "red.png"], "--mmproj"),
        (["--edgeinstant-voice", args.model, "--out", "unused.wav"], "general.architecture"),
        (["--mmproj", args.model], "general.architecture"),
        (["--max-tokens", "129"], "context"),
        (["--tts-mmproj", args.model], "--tts-model"),
    ]:
        budget = [] if "--max-tokens" in options else ["--max-tokens", "1"]
        cmd = [args.bin / "rust-model-inference", *common, "--prompt", "question", *budget, *options]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        if not result.returncode or expect not in result.stderr:
            raise ValueError(f"expected rejection for {options}, got {result.returncode}: {result.stderr[-500:]}")
        print("rejected", options[0], flush=True)
    server = subprocess.Popen([args.bin / "rust-model-server", *common, "--host", "127.0.0.1",
                               "--port", str(args.port)])
    try:
        for _ in range(240):
            if server.poll() is not None:
                raise RuntimeError("server exited")
            try:
                with socket.create_connection(("127.0.0.1", args.port), timeout=1):
                    break
            except OSError:
                time.sleep(.25)
        for text, count in [("<|image_pad|>", 1), ("<|audio_pad|>", 1), ("question", 129)]:
            body = dict(messages=[dict(role="user", content=text)], max_tokens=count, stream=True)
            request = urllib.request.Request(
                f"http://127.0.0.1:{args.port}/v1/chat/completions",
                json.dumps(body).encode(), {"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=90) as response:
                    raise ValueError(f"unexpected streaming response {response.status}")
            except urllib.error.HTTPError as error:
                if error.code != 400:
                    raise
                print("HTTP 400 before streaming", text, count)
    finally:
        server.terminate()
        server.wait()


if __name__ == "__main__":
    main()
