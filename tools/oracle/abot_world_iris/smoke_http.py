"""Exercise the actual Iris video endpoint over loopback using the oracle fixture."""
import argparse
import base64
import io
import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image


def inline(path):
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path, help="request.json written by the oracle")
    parser.add_argument("url")
    parser.add_argument("output", type=Path)
    parser.add_argument("--stream", action="store_true")
    args = parser.parse_args()
    request = json.loads(args.fixture.read_text())
    request["first_frame"] = inline(request["first_frame"])
    request["references"] = {name: inline(path) for name, path in request["references"].items()}
    expected = 1 + request["blocks"] * 12
    args.output.mkdir(parents=True, exist_ok=True)

    def post(body):
        return urllib.request.urlopen(
            urllib.request.Request(args.url, json.dumps(body).encode(),
                                   {"Content-Type": "application/json"}),
            timeout=1200,
        )

    for bad, code in [
        (dict(request, first_frame="/etc/passwd"), 400),
        (dict(request, width=33), 400),
        (dict(request, unknown=True), 422),
    ]:
        try:
            with post(bad):
                raise AssertionError(f"request should have failed with {code}")
        except urllib.error.HTTPError as error:
            assert error.code == code, (code, error.code, error.read())
    started = time.monotonic()
    with post(request) as response:
        assert response.headers.get_content_type() == "video/mp4"
        mp4 = args.output / "out.mp4"
        mp4.write_bytes(response.read())
    decode = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(mp4), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        check=True, capture_output=True,
    ).stdout
    assert len(decode) == request["width"] * request["height"] * 3 * expected
    result = dict(frames=expected, width=request["width"], height=request["height"],
                  mp4_seconds=time.monotonic() - started, http_errors=[400, 400, 422])
    if args.stream:
        started = time.monotonic()
        count = 0
        event = None
        first = None
        done = None
        with post(dict(request, stream=True)) as response:
            assert response.headers.get_content_type() == "text/event-stream"
            for raw in response:
                line = raw.decode().strip()
                if line.startswith("event:"):
                    event = line.split(":", 1)[1].strip()
                if line.startswith("data:") and event == "frame":
                    data = json.loads(line.split(":", 1)[1])
                    assert data["index"] == count
                    with Image.open(io.BytesIO(base64.b64decode(data["png"]))) as img:
                        assert (img.width, img.height, img.mode) == (request["width"], request["height"], "RGB")
                        img.save(args.output / f"stream-{count:02}.png")
                    count += 1
                    if first is None:
                        first = time.monotonic() - started
                if line.startswith("data:") and event == "done":
                    done = json.loads(line.split(":", 1)[1])
                assert event != "error", line
        assert done == {"frames": expected, "fps": request["fps"]}, done
        assert count == expected
        result.update(sse_frames=count, sse_first_seconds=first, sse_seconds=time.monotonic() - started)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
