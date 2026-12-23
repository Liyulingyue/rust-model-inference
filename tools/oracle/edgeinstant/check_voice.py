"""Exercise the native voice CLI, PCM streaming and a duplex conversation on loopback."""
import argparse
import base64
import io
import json
import os
from pathlib import Path
import re
import socket
import select
import subprocess
import time
import urllib.error
import urllib.request
import wave

import numpy as np
from websockets.sync.client import connect


def waveform(data):
    with wave.open(io.BytesIO(data)) as reader:
        assert (reader.getnchannels(), reader.getsampwidth(), reader.getframerate()) == (1, 2, 24000)
        data = reader.readframes(reader.getnframes())
    assert data and len(data) % 3840 == 0 and any(data)
    return np.frombuffer(data, "<i2").astype("f")


def report(name, ref, actual):
    assert ref.shape == actual.shape
    delta = np.linalg.norm(actual - ref) / np.linalg.norm(ref)
    print(name, len(actual), "rel_l2", float(delta), flush=True)
    assert delta <= .002


def check_residency(request, log, reference):
    """An intervening utterance must not affect the next forced continuation."""
    def snapshot():
        text = log.read_text()
        uploaded = re.findall(r"static_upload_bytes: (\d+)", text)
        assert uploaded, "missing GPU upload counter"
        return int(uploaded[-1]), text.count("prefix_reused=true"), text.count("decoder_reused=true")

    initial, hits, leases = snapshot()
    with request("Good morning.") as reply:
        other = waveform(reply.read())
        assert not np.array_equal(reference, other)
    with request() as reply:
        repeated = waveform(reply.read())
        assert np.array_equal(reference, repeated), "prompt or causal state leaked between utterances"
    final, next_hits, next_leases = snapshot()
    assert next_hits - hits == next_leases - leases == 2
    assert final == initial, (initial, final)
    print("resident alternate prompts, repeated PCM identical, static upload delta", final - initial, flush=True)


def exercise_socket(port):
    with connect(f"ws://127.0.0.1:{port}/v1/realtime", ping_interval=None, close_timeout=3) as ws:
        def send(kind, **data):
            ws.send(json.dumps({"type": kind, **data}))

        states = []

        def wait(kind, retired=None):
            while True:
                msg = json.loads(ws.recv(timeout=300))
                print(msg["type"], msg.get("response_id"), msg.get("seq"), msg.get("message", ""),
                      round(time.monotonic() - start, 2), flush=True)
                if retired is not None:
                    assert msg.get("response_id") != retired
                if msg["type"] == "input_audio_buffer.state":
                    states.append(msg)
                if msg["type"] == kind:
                    return msg
                assert msg["type"] != "error", msg

        def microphone(playing=False):
            send("input_audio_buffer.append", audio=base64.b64encode(bytes(5120)).decode(),
                 playing=playing)

        start = time.monotonic()
        wait("session.created")
        send("session.update", auto_response=False, max_tokens=3)
        wait("session.updated")
        send("input_audio_buffer.append", audio="AAAA")
        wait("error")
        microphone()
        state = wait("input_audio_buffer.state")
        assert not state["playing"] and len(state["probabilities"]) == 8
        assert abs(sum(state["probabilities"][:6]) - 1) < 1e-5
        send("input_audio_buffer.commit")
        first = wait("response.created")["response_id"]
        send("response.audio.ack", response_id=first, seq=100000)
        wait("error")
        frame = wait("response.audio.delta")
        assert frame["seq"] == 1 and len(base64.b64decode(frame["delta"])) == 3840
        send("response.audio.ack", response_id=first, seq=1)
        microphone(True)
        send("response.cancel", response_id=first)
        cancelled = wait("response.cancelled")
        assert cancelled["seq"] == 1 and cancelled["heard"] == ""
        send("response.audio.ack", response_id=first, seq=2)
        wait("error", retired=first)
        state = states[1] if len(states) > 1 else wait("input_audio_buffer.state", retired=first)
        assert state["playing"]
        send("response.create")
        second = wait("response.created", retired=first)["response_id"]
        assert second != first
        seq = 0
        while True:
            msg = json.loads(ws.recv(timeout=300))
            assert msg.get("response_id") == second, msg["type"]
            if msg["type"] == "response.audio.delta":
                seq += 1
                assert msg["seq"] == seq and len(base64.b64decode(msg["delta"])) == 3840
                send("response.audio.ack", response_id=second, seq=seq)
            elif msg["type"] == "response.done":
                assert seq > 0 and seq == msg["frames"]
                break
            else:
                assert msg["type"] == "response.text.delta"
        played = wait("response.played")
        assert played["heard"] == msg["text"]
        print("confirmed", seq, played["heard"], flush=True)


def media_chat(port, fixtures):
    for kind, file, prompt in [("audio", "tone.wav", "Is there a sound?"),
                               ("video", "red.mp4", "What color is the video?")]:
        def fetch(stream):
            data = base64.b64encode((fixtures / file).read_bytes()).decode()
            payload = dict(prompt=prompt, temperature=0, stream=stream, max_tokens=3,
                           output_audio=True, **{kind: data})
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/{kind}/chat",
                                         json.dumps(payload).encode(), {"Content-Type": "application/json"})
            return urllib.request.urlopen(req, timeout=600)

        with fetch(False) as response:
            result = json.load(response)
            ref = waveform(base64.b64decode(result["audio"]["data"]))
            assert len(ref) == result["samples"] == result["speech_frames"] * 1920
        pcm = bytearray()
        text = ""
        done = False
        with fetch(True) as response:
            for row in response:
                if row.startswith(b"event:"):
                    event = row[6:].strip()
                if not row.startswith(b"data:"):
                    continue
                msg = json.loads(row[5:])
                if event == b"delta":
                    text += msg["text"]
                elif event == b"audio":
                    block = base64.b64decode(msg["audio"])
                    assert len(block) == 3840
                    pcm.extend(block)
                elif event == b"done":
                    assert msg["text"] == text == result["text"] and msg["samples"] == len(ref)
                    done = True
                else:
                    raise AssertionError(msg)
        assert done
        report(kind + " chat batch-SSE", ref, np.frombuffer(pcm, "<i2").astype("f"))


def replay(args, common, env):
    with wave.open(str(args.fixtures / "spoken.wav")) as f:
        assert (f.getnchannels(), f.getsampwidth(), f.getframerate()) == (1, 2, 16000)
        raw = f.readframes(f.getnframes())
    frame = 5120
    raw = raw.ljust((len(raw) + frame-1) // frame * frame + 8 * frame, b"\0")
    proc = subprocess.Popen([args.bin / "rust-model-inference", *common, "--duplex"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0, env=env)
    times = []
    decisions = []
    states = []

    def send(kind, **data):
        proc.stdin.write(json.dumps({"type": kind, **data}).encode() + b"\n")

    def receive():
        assert select.select([proc.stdout], [], [], 480)[0], "duplex worker timed out"
        msg = json.loads(proc.stdout.readline())
        kind = msg["type"]
        if kind == "input_audio_buffer.decision":
            decisions.append(msg["action"])
        if kind == "input_audio_buffer.state":
            previous = states[-1] if states else -1
            assert msg["covered_frames"] == msg["frame"] - previous > 0
            states.append(msg["frame"])
        assert kind != "error", msg
        print(kind, msg.get("frame"), msg.get("action", ""), flush=True)
        return msg

    try:
        assert receive()["type"] == "session.created"
        send("session.update", max_tokens=3, auto_response=args.only != "window")
        assert receive()["type"] == "session.updated"
        if args.only == "window":
            # The same voiced 160 ms interval, following an empty history.
            data = raw[32000:32000+frame]
            assert len(data) == frame and any(data)
            send("input_audio_buffer.append", audio=base64.b64encode(data).decode(), playing=False)
            state = receive()
            assert state["type"] == "input_audio_buffer.state" and state["frame"] == 0
            probs = state["probabilities"]
            assert len(probs) == 8 and all(0 <= v <= 1 for v in probs)
            assert abs(sum(probs[:6]) - 1) < 1e-5
            (args.out / "window.json").write_text(json.dumps(probs) + "\n")
            return
        if args.only == "paced":
            # Warm up before sampling the actual microphone clock. A reset
            # starts the recording in an empty acoustic window.
            zero = base64.b64encode(bytes(frame)).decode()
            send("input_audio_buffer.append", audio=zero)
            assert receive()["type"] == "input_audio_buffer.state"
            send("input_audio_buffer.clear")
            assert receive()["type"] == "input_audio_buffer.cleared"
            started = time.monotonic()
            count = len(raw) // frame
            assert count <= 32
            for i in range(count):
                time.sleep(max(0., started + .16 * i - time.monotonic()))
                data = raw[i * frame:(i + 1) * frame]
                send("input_audio_buffer.append", audio=base64.b64encode(data).decode())
            while states[-1] < count:
                receive()
            print("paced frames", count, "readings", len(states) - 1,
                  "elapsed", time.monotonic() - started, flush=True)
            # Flush an endpoint when the final silence frames were coalesced.
            for i in range(2):
                if decisions:
                    break
                send("input_audio_buffer.append", audio=zero)
                while states[-1] < count + 1 + i:
                    receive()
            while not decisions:
                receive()
            print("paced decisions", decisions, "elapsed", time.monotonic() - started, flush=True)
            return
        for i in range(0, len(raw), frame):
            t = time.monotonic()
            send("input_audio_buffer.append", audio=base64.b64encode(raw[i:i+frame]).decode())
            while True:
                msg = receive()
                if msg["type"] == "input_audio_buffer.state":
                    assert msg["frame"] == i // frame
                    times.append(time.monotonic() - t)
                    break
            if decisions:
                break
        if not decisions:
            while not decisions:
                receive()
        print("decisions", decisions, "first window", times[0], "median", np.median(times), flush=True)
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bin", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--compute", choices=["auto", "cpu", "vulkan"], default="cpu")
    p.add_argument("--kv-cache", choices=["f16", "f32"], default="f16")
    p.add_argument("--port", type=int, default=19676)
    p.add_argument("--trace", action="store_true")
    p.add_argument("--residency", action="store_true", help="check strict Vulkan reuse in the HTTP test")
    p.add_argument("--only", choices=["cli", "ws", "http", "media", "stdio", "paced", "window", "sampled"])
    p.add_argument("--fixtures", type=Path)
    args = p.parse_args()
    if args.only in ("media", "stdio", "paced", "window") and not args.fixtures:
        p.error("--fixtures required for this check")
    root, out = args.model.parent, args.out
    out.mkdir(parents=True, exist_ok=True)
    common = ["--model", args.model, "--mmproj", root / "edgeinstant-mmproj.gguf",
              "--edgeinstant-voice", root / "edgeinstant-voice.gguf", "--threads", "4",
              "--max-context", "1024", "--compute", args.compute, "--kv-cache", args.kv_cache]
    env = os.environ.copy()
    if args.residency:
        if args.compute != "vulkan" or args.only not in (None, "http"):
            p.error("--residency requires --compute vulkan and the HTTP test")
        env["RMI_COMPUTE_TRACE"] = "1"
    if args.trace:
        env.update(RMI_PARITY_TRACE=str(out / "trace"),
                   RMI_PARITY_FILTER="edgeinstant.voice_feature,edgeinstant.microphone,edgeinstant.candidate,edgeinstant.input")
    if args.only in ("stdio", "paced", "window"):
        return replay(args, common, env)
    sample = "你好，欢迎使用语音助手。"
    if args.only == "sampled":
        subprocess.run([args.bin / "rust-model-inference", *common, "--tts", "--prompt", sample,
                        "--seed", "42", "--out", out / "zh.wav"], env=env, check=True, timeout=600)
    if args.only in (None, "cli"):
        for name, opts in [("read", ["--tts", "--prompt", "Hello."]),
                           ("reply", ["--prompt", "Say Hello.", "--max-tokens", "3"])]:
            start = time.monotonic()
            dest = out / f"{name}.wav"
            subprocess.run([args.bin / "rust-model-inference", *common, *opts, "--temp", "0",
                            "--out", dest], env=env, check=True, timeout=600)
            samples = waveform(dest.read_bytes())
            print(name, len(samples), round(time.monotonic() - start, 3), flush=True)
    if args.only == "cli":
        return
    with (out / "server.log").open("w") as log:
        server = subprocess.Popen([args.bin / "rust-model-server", *common, "--host", "127.0.0.1",
                                   "--port", str(args.port)], stdout=log, stderr=log, env=env)
        try:
            for _ in range(600):
                if server.poll() is not None:
                    raise RuntimeError("server exited, check server.log")
                try:
                    with socket.create_connection(("127.0.0.1", args.port), timeout=1):
                        break
                except OSError:
                    time.sleep(.2)
            if args.only == "sampled":
                url = f"http://127.0.0.1:{args.port}/v1/audio/speech"
                data = json.dumps(dict(input=sample, seed=42)).encode()
                req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=600) as r:
                    report("sampled CLI-HTTP", waveform((out / "zh.wav").read_bytes()), waveform(r.read()))
                return
            if args.only in (None, "http"):
                url = f"http://127.0.0.1:{args.port}/v1/audio/speech"
                def request(text="Hello.", **params):
                    data = json.dumps(dict(input=text, temperature=0, **params)).encode()
                    req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
                    return urllib.request.urlopen(req, timeout=600)
                for opts in [dict(text=""), dict(response_format="wav", stream=True),
                             dict(text="<|im_start|>"), dict(text="<|endoftext|>"), dict(voice="unknown")]:
                    try:
                        with request(**opts):
                            raise AssertionError(f"accepted {opts}")
                    except urllib.error.HTTPError as e:
                        assert e.code == 400
                with request() as r:
                    ref = waveform(r.read())
                if (out / "read.wav").exists():
                    report("cli-http", ref, waveform((out / "read.wav").read_bytes()))
                start = time.monotonic()
                with request(stream=True, response_format="pcm") as r:
                    first = r.read(3840)
                    latency = time.monotonic() - start
                    pcm = first + r.read()
                print("first frame", latency, "seconds, duration", len(pcm)/48000,
                      "elapsed", time.monotonic()-start, flush=True)
                report("wav-pcm", ref, np.frombuffer(pcm, "<i2").astype("f"))
                if args.residency:
                    check_residency(request, out / "server.log", ref)
            if args.fixtures and args.only in (None, "media"):
                media_chat(args.port, args.fixtures)
            if args.only in (None, "ws"):
                exercise_socket(args.port)
        finally:
            server.terminate()
            server.wait(timeout=15)


if __name__ == "__main__":
    main()
