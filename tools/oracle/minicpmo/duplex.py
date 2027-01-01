"""Prepare a ten-unit replay and check CLI JSONL or the live WebSocket."""

import argparse
import base64
import json
import time
import wave
from pathlib import Path

import numpy as np


def save(path, samples, rate):
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        f.writeframes(samples)


def prepare(out, config, recording, reference, image):
    with wave.open(str(recording)) as f:
        assert (f.getnchannels(), f.getsampwidth(), f.getframerate()) == (1, 2, 16000)
        assert f.getnframes() < 160000
        pcm = f.readframes(f.getnframes()).ljust(320000, b"\0")
    save(out / "microphone.wav", pcm, 16000)
    mask = json.loads(config.read_text())["bad_token_ids"]
    (out / "mask.txt").write_text(" ".join(map(str, mask)))
    with (out / "input.jsonl").open("w") as f:
        update = {
            "type": "session.update",
            "temperature": 0,
            "tts_temperature": 0.8,
            "seed": 17,
        }
        if reference:
            update["reference_audio"] = base64.b64encode(
                reference.read_bytes()
            ).decode()
        print(json.dumps(update), file=f)
        for i in range(0, len(pcm), 32000):
            audio = base64.b64encode(pcm[i : i + 32000]).decode()
            unit = {"type": "input_audio_buffer.append", "audio": audio}
            if i == 0 and image:
                unit["image"] = base64.b64encode(image.read_bytes()).decode()
            print(json.dumps(unit), file=f)


def websocket(args):
    from websockets.sync.client import connect

    events = []
    units = [
        json.loads(line)
        for line in (args.directory / "input.jsonl").read_text().splitlines()
    ]
    start = time.monotonic()
    with connect(args.url, ping_timeout=600) as ws:

        def cancel(event):
            ws.send(
                json.dumps(
                    {"type": "response.cancel", "response_id": event["response_id"]}
                )
            )

        def receive(timeout=900):
            event = json.loads(ws.recv(timeout=timeout))
            events.append(event)
            print(
                round(time.monotonic() - start, 3),
                event["type"],
                event.get("frame", ""),
                flush=True,
            )
            assert event["type"] != "error", event
            if (
                args.paced
                and args.cancel
                and event["type"] == "response.audio.delta"
                and event["seq"] == 1
            ):
                cancel(event)
            return event

        def append(chunk):
            nonlocal due
            pcm = base64.b64decode(chunk["audio"])
            size = 640 if args.paced else 12480
            for i in range(0, len(pcm), size):
                if args.paced:
                    due += 0.02
                    while (delay := due - time.monotonic()) > 0:
                        try:
                            receive(delay)
                        except TimeoutError:
                            break
                audio = base64.b64encode(pcm[i : i + size]).decode()
                part = {"type": chunk["type"], "audio": audio}
                if i == 0 and "image" in chunk:
                    part["image"] = chunk["image"]
                ws.send(json.dumps(part))

        assert receive()["type"] == "session.created"
        ws.send(json.dumps(units[0]))
        assert receive()["type"] == "session.updated"
        due = time.monotonic()
        for i, chunk in enumerate(units[1:], 1):
            append(chunk)
            if args.cancel and not args.paced and i == 5:
                while True:
                    event = receive()
                    if event["type"] == "response.created":
                        cancel(event)
                        break
                    assert event.get("frame", 0) < 4 or event["action"] == "speak"
                while receive()["type"] != "response.cancelled":
                    pass
        ws.send(json.dumps({"type": "session.finish"}))
        while receive()["type"] != "session.closed":
            pass
    return events


def compare_prefix(args, expected, actual):
    """Only compare scores up to and including the first different draw."""
    trace, logits = args.trace
    rows = [
        Path(row["binary_path"])
        for row in map(json.loads, trace.read_text().splitlines())
        if row["name"] == "result_output"
    ]
    units = (args.directory / "input.jsonl").read_text().splitlines()[1:]
    assert len(units) == len(actual)
    oracle = np.fromfile(logits, "<f4").reshape(sum(map(len, expected)), -1)
    pos = count = 0
    diff = norm = 0.0
    for i, (unit, gold, got) in enumerate(zip(units, expected, actual)):
        # Skip <unit>, optional image delimiters and 64 queries, then the
        # first nine microphone rows. The tenth predicts the first control.
        pos += 10 + (66 if "image" in json.loads(unit) else 0)
        for j, (a, b) in enumerate(zip(gold, got)):
            x = oracle[count].astype(np.float64)
            y = np.fromfile(rows[pos], "<f4").astype(np.float64)
            assert x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all()
            diff += np.sum((x - y) ** 2)
            norm += np.sum(x**2)
            pos += 1
            count += 1
            if a != b:
                print(f"frame {i}, draw {j}, raw logits for {a} and {b}")
                print("reference", x[[a, b]], "Rust", y[[a, b]])
                break
        if gold != got:
            break
    else:
        assert pos == len(rows)
    print(count, "same-prefix rows, relative L2", np.sqrt(diff / norm))


def compare(events, args):
    assert (
        events[0]["type"] == "session.created"
        and events[-1]["type"] == "session.closed"
    )
    assert (events[0]["input_rate"], events[0]["output_rate"]) == (16000, 24000)
    decisions = [e for e in events if e["type"] == "input_audio_buffer.decision"]
    assert [e["frame"] for e in decisions] == list(range(10))
    if args.cancel:
        pos = next(i for i, e in enumerate(events) if e["type"] == "response.cancelled")
        assert not any(e["type"].startswith("response.") for e in events[pos + 1 :])
        assert decisions[-1]["action"] == "listen"
        return
    expected = [json.loads(line) for line in args.tokens.read_text().splitlines()]
    actual = [e["token_ids"] for e in decisions]
    assert len(expected) == len(actual)
    assert all(
        e["action"] == ("listen" if tokens[-1] == 151705 else "speak")
        for e, tokens in zip(decisions, actual)
    )
    response = [e for e in events if e["type"].startswith("response.")]
    assert (
        response[0]["type"] == "response.created"
        and response[-1]["type"] == "response.done"
        and not response[-1].get("incomplete")
    )
    assert {e["response_id"] for e in response} == {1}
    audio = [e for e in response if e["type"] == "response.audio.delta"]
    assert [e["seq"] for e in audio] == list(range(1, response[-1]["frames"] + 1))
    packets = [base64.b64decode(e["delta"], validate=True) for e in audio]
    assert all(packet and len(packet) % 2 == 0 for packet in packets)
    print("PCM samples per packet", [len(packet) // 2 for packet in packets])
    pcm = b"".join(packets)
    samples = np.frombuffer(pcm, dtype="<i2")
    assert len(samples) > 24000 and np.std(samples) > 10
    text = "".join(e["delta"] for e in response if e["type"] == "response.text.delta")
    print(sum(map(len, actual)), "tokens,", len(samples), "PCM samples,", text)
    save(args.output, pcm, 24000)
    if args.trace:
        compare_prefix(args, expected, actual)
    if actual != expected:
        for name, units in [("expected", expected), ("observed", actual)]:
            print(name, "".join("L" if u[-1] == 151705 else "S" for u in units))
        for i, (a, b) in enumerate(zip(actual, expected)):
            assert a == b, f"frame {i}: got {a}, expected {b}"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--prepare", nargs=2, type=Path, metavar=("TOKENIZER_CONFIG", "WAV")
    )
    source.add_argument("--events", type=Path)
    source.add_argument("--url")
    p.add_argument("--cancel", action="store_true")
    p.add_argument(
        "--paced", action="store_true", help="send 20 ms packets in real time"
    )
    p.add_argument("--reference", type=Path, help="add a voice WAV to the fixture")
    p.add_argument("--image", type=Path, help="place an image in the first unit")
    p.add_argument("--tokens", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--trace", type=Path, nargs=2, metavar=("RUST_JSONL", "LLAMA_F32"))
    args = p.parse_args()
    if args.paced and not args.url:
        p.error("--paced requires --url")
    if args.trace and (not args.events or args.cancel):
        p.error("--trace requires a complete CLI replay with --events")
    if args.prepare:
        args.directory.mkdir(exist_ok=True, parents=True)
        prepare(args.directory, *args.prepare, args.reference, args.image)
    elif args.reference or args.image:
        p.error("--reference and --image apply to --prepare")
    elif not args.cancel and not (args.tokens and args.output):
        p.error("supply --tokens and --output for a normal replay")
    else:
        result = (
            websocket(args)
            if args.url
            else [json.loads(line) for line in args.events.read_text().splitlines()]
        )
        compare(result, args)
