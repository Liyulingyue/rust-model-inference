"""Replay real-time capture and playback clocks against the JSONL endpoint."""

import argparse
import base64
import json
from pathlib import Path
from queue import Empty, Queue
import statistics
import subprocess
import threading
import time
import wave

VOICE_ACTIVITY = {"input_audio_buffer.speech_started", "input_audio_buffer.speech_stopped"}


def replay(proc, pcm, count, serial):
    events = Queue()

    def read():
        try:
            for line in proc.stdout:
                events.put((time.monotonic(), json.loads(line)))
        finally:
            events.put((time.monotonic(), {"type": "closed"}))

    threading.Thread(target=read, daemon=True).start()

    def send(kind, **data):
        proc.stdin.write(json.dumps(dict(type=kind, **data)).encode() + b"\n")
        proc.stdin.flush()

    def get(timeout):
        t, msg = events.get(timeout=timeout)
        if msg["type"] in ("error", "closed"):
            raise RuntimeError(msg)
        return t, msg

    def expect(kind):
        t, msg = get(180)
        assert msg["type"] == kind, msg
        return t, msg

    expect("session.created")
    send("session.update", auto_response=False, max_tokens=3)
    expect("session.updated")
    if serial:
        times = []
        for i in range(serial):
            frame = pcm[5120*i:5120*(i+1)].ljust(5120, b"\0")
            data = base64.b64encode(frame).decode()
            start = time.monotonic()
            send("input_audio_buffer.append", audio=data)
            t, state = get(180)
            while state["type"] in VOICE_ACTIVITY:
                assert 0 <= state["frame"] < i
                t, state = get(180)
            assert state["type"] == "input_audio_buffer.state", state
            assert state["frame"] == i and state["covered_frames"] == 1
            times.append(t - start)
        return dict(input_frames=serial, first_s=times[0],
                    median_after_first_s=statistics.median(times[1:]),
                    warm_states_over_160ms=sum(t > .16 for t in times[1:]), state_seconds=times)

    send("input_audio_buffer.append", audio=base64.b64encode(bytes(5120)).decode())
    _, warm = expect("input_audio_buffer.state")
    assert warm["frame"] == 0
    start = time.monotonic()
    send("input_audio_buffer.commit")
    _, created = expect("response.created")
    job = created["response_id"]
    # Start both simulated devices on the first PCM. Never report an ACK
    # until the full 80 ms of that particular frame has actually elapsed.
    arrival, capture, latency, playing = [], [], [], []
    acked = last_state = 0
    playback_end = stalls = 0.
    next_input = next_ack = float("inf")
    finished = played = False
    while not (played and last_state == len(capture)):
        now = time.monotonic()
        if now - start > 240:
            raise RuntimeError("duplex replay timed out")
        if now >= next_ack:
            acked += 1
            send("response.audio.ack", response_id=job, seq=acked)
            next_ack = next_ack + .08 if acked < len(arrival) else float("inf")
        if (finished and acked == len(arrival)) or (count and len(capture) >= count):
            next_input = float("inf")
        if now >= next_input:
            offset = len(capture) * 5120
            data = pcm[offset:offset+5120].ljust(5120, b"\0")
            capture.append(now)
            # An open response can run out of playable samples. Record the
            # actual playback state at capture, including any underruns.
            playing.append(now < playback_end)
            send("input_audio_buffer.append", audio=base64.b64encode(data).decode(),
                 playing=playing[-1])
            next_input += .16
        try:
            t, msg = get(max(0., min(1., min(next_input, next_ack) - time.monotonic())))
        except Empty:
            continue
        kind = msg["type"]
        if kind == "input_audio_buffer.state":
            assert msg["frame"] - last_state == msg["covered_frames"] > 0
            last_state = msg["frame"]
            assert msg["playing"] == playing[last_state - 1]
            latency.append(t - capture[last_state - 1])
            continue
        if kind in VOICE_ACTIVITY:
            # Voice activity is reported for input frames even in manual mode.
            assert 0 <= msg["frame"] <= last_state
            continue
        assert msg.get("response_id") == job, msg
        if kind == "response.audio.delta":
            assert msg["seq"] == len(arrival) + 1 and len(base64.b64decode(msg["delta"])) == 3840
            if not arrival:
                next_input = t
            else:
                stalls += max(0., t - playback_end)
            playback_end = max(t, playback_end) + .08
            if acked == len(arrival):
                next_ack = playback_end
            arrival.append(t)
        elif kind == "response.done":
            assert arrival and msg["frames"] == len(arrival)
            finished = True
        elif kind == "response.played":
            assert finished and acked == len(arrival)
            played = True
        else:
            assert kind == "response.text.delta", kind
    assert latency and last_state == len(capture)
    assert len(capture) == len(latency), "manual mode must not merge observations"
    skew = [t - (arrival[0] + i * .16) for i, t in enumerate(capture)]
    gaps = [b-a for a, b in zip(arrival, arrival[1:])]
    return dict(first_pcm_s=arrival[0]-start, pcm_s=.08*len(arrival),
                pcm_frames=len(arrival), max_gap_s=max(gaps, default=0),
                gaps_over_80ms=sum(t > .08 for t in gaps),
                states_over_160ms=sum(t > .16 for t in latency),
                max_capture_lateness_s=max(skew),
                playback_stall_s=stalls, input_frames=len(capture), playing_frames=sum(playing),
                state_events=len(latency), merged_frames=len(capture)-len(latency),
                median_state_s=statistics.median(latency), max_state_s=max(latency))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bin", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("recording", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--capture-frames", type=int, default=0,
                      help="limit input to this many 160 ms frames, zero continues through playback")
    mode.add_argument("--serial", type=int, metavar="N",
                      help="only measure N sequential microphone requests, waiting for each state")
    p.add_argument("--compute", choices=["cpu", "auto", "vulkan"], default="vulkan")
    p.add_argument("--kv-cache", choices=["f16", "f32"], default="f16")
    args = p.parse_args()
    if args.capture_frames < 0:
        p.error("--capture-frames must be nonnegative")
    if args.serial is not None and args.serial < 2:
        p.error("--serial requires at least two frames")
    root = args.model.parent
    with wave.open(str(args.recording)) as f:
        assert (f.getnchannels(), f.getsampwidth(), f.getframerate()) == (1, 2, 16000)
        pcm = f.readframes(f.getnframes())
    proc = subprocess.Popen([
        args.bin / "rust-model-inference", "--model", args.model,
        "--mmproj", root / "edgeinstant-mmproj.gguf",
        "--edgeinstant-voice", root / "edgeinstant-voice.gguf",
        "--threads", "4", "--max-context", "1024", "--compute", args.compute,
        "--kv-cache", args.kv_cache, "--duplex",
    ], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        print(json.dumps(replay(proc, pcm, args.capture_frames, args.serial), indent=2))
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


if __name__ == "__main__":
    main()
