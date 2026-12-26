"""Compare captured CLI, /audio/speech and spoken JSON/SSE responses."""

import argparse
import base64
import io
import json
import wave
from pathlib import Path

import numpy as np


def pcm(wav):
    with wave.open(io.BytesIO(wav)) as f:
        assert (f.getnchannels(), f.getsampwidth(), f.getframerate()) == (1, 2, 24000)
        data = f.readframes(f.getnframes())
        assert len(data) == f.getnframes() * 2
        return data


def audio(event, fmt):
    assert (event["format"], event["channels"], event["sample_rate"]) == (fmt, 1, 24000)
    key = "data" if fmt == "wav" else "audio"
    return base64.b64decode(event[key], validate=True)


def sse(path):
    kind = None
    text = []
    chunks = []
    done = None
    for line in path.read_text().splitlines():
        if line.startswith("event:"):
            kind = line[6:].strip()
        elif line.startswith("data:"):
            assert done is None
            event = json.loads(line[5:])
            if kind == "audio":
                chunks.append(audio(event, "pcm16"))
            elif kind == "delta":
                text.append(event["text"])
            else:
                assert kind == "done", event
                done = event
            kind = None
    assert chunks and done and done["text"] == "".join(text)
    return b"".join(chunks), done


def compare(cli, outputs):
    reference = np.frombuffer(pcm(cli.read_bytes()), "<i2").astype(np.float64)
    norm = np.linalg.norm(reference)
    assert norm > 0
    metadata = None
    for path in outputs:
        summary = None
        if path.suffix == ".sse":
            data, summary = sse(path)
        elif path.suffix == ".json":
            summary = json.loads(path.read_text())
            data = pcm(audio(summary.pop("audio"), "wav"))
        elif path.suffix == ".pcm":
            data = path.read_bytes()
        else:
            data = pcm(path.read_bytes())
        samples = np.frombuffer(data, "<i2")
        assert samples.shape == reference.shape
        if summary is not None:
            assert summary["samples"] == samples.size and summary["speech_tokens"] > 0
            if metadata is not None:
                assert summary == metadata, (summary, metadata)
            metadata = summary
        error = np.linalg.norm(samples - reference) / norm
        print(path.name, samples.size, "samples, relative L2", error)
        assert error <= 0.1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli_wav", type=Path)
    parser.add_argument("outputs", nargs="+", type=Path)
    args = parser.parse_args()
    compare(args.cli_wav, args.outputs)
