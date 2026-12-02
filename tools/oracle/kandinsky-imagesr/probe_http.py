"""Compare the local ImageSR HTTP endpoint to a CLI PNG and exercise request errors."""

import argparse
import base64
import io
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image


def post(endpoint, request, status):
    request = urllib.request.Request(
        endpoint, json.dumps(request).encode(), headers={"Content-Type": "application/json"},
    )
    try:
        # A full CPU render can take over an hour on a shared host.
        timeout = 4 * 3600 if status == 200 else 30
        with urllib.request.urlopen(request, timeout=timeout) as response:
            actual = response.status
            body = response.read()
            content_type = response.headers.get_content_type()
    except urllib.error.HTTPError as error:
        actual, body, content_type = error.code, error.read(), None
    if actual != status:
        raise RuntimeError(f"Expected HTTP {status}, got {actual}: {body[:200]!r}")
    if status == 200 and content_type != "image/png":
        raise RuntimeError(f"Expected image/png, got {content_type}")
    return body


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8080")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--cli-png", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scale", type=int, choices=(1, 2, 4), required=True)
    args = parser.parse_args()
    endpoint = args.base + "/v1/images/upscale"
    image = "data:image/png;base64," + base64.b64encode(args.image.read_bytes()).decode()
    post(endpoint, {"image": image, "options": {"upscale_factor": 3}}, 400)
    post(endpoint, {"image": image, "options": {"prompt": "unsupported"}}, 422)
    post(endpoint, {"image": args.image.resolve().as_uri()}, 400)
    post(args.base + "/v1/images/generations", {"prompt": "unsupported"}, 404)
    start = time.perf_counter()
    png = post(endpoint, {"image": image, "options": {"upscale_factor": args.scale}}, 200)
    seconds = time.perf_counter() - start
    args.out.write_bytes(png)
    if args.cli_png:
        cli = Image.open(args.cli_png).convert("RGB")
        http = Image.open(io.BytesIO(png)).convert("RGB")
        if cli.size != http.size or cli.tobytes() != http.tobytes():
            raise SystemExit("CLI and HTTP RGB pixels differ on the same settings")
    print(json.dumps({"elapsed_s": seconds, "http_errors": [400, 422, 400, 404],
                      "matches_cli": True if args.cli_png else None}))


if __name__ == "__main__":
    main()
