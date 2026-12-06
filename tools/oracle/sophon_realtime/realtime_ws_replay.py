"""Replay 16 kHz mono PCM16 speech against the Sophon /v1/realtime endpoint."""

from __future__ import annotations

import argparse
from array import array
import base64
from contextlib import contextmanager, ExitStack
import hashlib
import json
import math
from pathlib import Path
import sys
from time import monotonic, sleep
from urllib.parse import parse_qsl, urlencode, urlsplit
import wave

import websocket


INPUT_RATE = 16_000
OUTPUT_RATE = 24_000
CHUNK_MS = 100
CHUNK_BYTES = INPUT_RATE * CHUNK_MS // 1000 * 2
SILENCE = bytes(CHUNK_BYTES)
CREATED = "response.created"
DELTA = "response.output_audio.delta"
DONE = "response.done"
START = "input_audio_buffer.speech_started"
STOP = "input_audio_buffer.speech_stopped"
COMMIT = "input_audio_buffer.committed"
LISTEN = "response.listen"
ACK = "playback.acknowledged"
OVERLAP = "overlap.decision"
MILESTONES = {
    CREATED, DELTA, DONE, START, STOP, COMMIT, LISTEN, ACK, OVERLAP,
    "session.created", "session.updated", "session.resumed", "session.replaced",
    "session.resync_required", "session.closed", "error",
}


class ReplayError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise ReplayError(message)


def identifier(body, key):
    value = body.get(key)
    require(isinstance(value, str) and value, f"missing {key} in {body}")
    return value


def read_pcm(path):
    with wave.open(str(path), "rb") as audio:
        require(
            (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) == (1, 2, INPUT_RATE),
            f"{path}: expected mono PCM16 WAV at {INPUT_RATE} Hz",
        )
        samples = audio.getnframes()
        pcm = audio.readframes(samples)
    require(samples and len(pcm) == samples * 2, f"{path}: empty or truncated WAV")
    return pcm


class Wire:
    def __init__(self, socket, timeout, events):
        self.socket = socket
        self.timeout = timeout
        self.events = events
        self.started = monotonic()

    def record(self, direction, event):
        row = {"ms": round((monotonic() - self.started) * 1000, 3), "direction": direction}
        for name in (
            "type", "event_id", "response_id", "item_id", "action", "audio_start_ms",
            "audio_end_ms", "played_ms", "committed_ms", "sample_rate_hz", "format",
            "response_create", "error", "metadata", "server_event_seq", "attachment_generation",
            "code", "reason",
        ):
            if name in event:
                row[name] = event[name]
        for name in ("session", "response"):
            nested = event.get(name)
            if isinstance(nested, dict):
                for key in ("id", "status", "status_details"):
                    if key in nested:
                        row[f"{name}_{key}"] = nested[key]
        for name in ("audio", "delta"):
            if isinstance(event.get(name), str):
                row[f"{name}_chars"] = len(event[name])
        self.events.append(row)

    def send(self, kind, **fields):
        event_id = f"replay-{len(self.events) + 1}"
        event = {"type": kind, "event_id": event_id, **fields}
        self.socket.settimeout(self.timeout)
        self.socket.send(json.dumps(event))
        self.record("send", event)
        return event_id

    def append(self, pcm):
        for offset in range(0, len(pcm), CHUNK_BYTES):
            chunk = pcm[offset : offset + CHUNK_BYTES].ljust(CHUNK_BYTES, b"\0")
            self.send("input_audio_buffer.append", audio=base64.b64encode(chunk).decode("ascii"))

    def recv(self, deadline):
        timeout = deadline - monotonic()
        if timeout <= 0:
            return None
        self.socket.settimeout(timeout)
        try:
            raw = self.socket.recv()
        except websocket.WebSocketTimeoutException:
            return None
        require(isinstance(raw, str) and raw, "WebSocket closed or sent non-text data")
        event = json.loads(raw)
        require(isinstance(event, dict) and isinstance(event.get("type"), str), "invalid event")
        self.record("recv", event)
        return event

    def expect(self, *kinds, skip=(), deadline=None):
        if deadline is None:
            deadline = monotonic() + self.timeout
        while (event := self.recv(deadline)) is not None:
            kind = event["type"]
            if kind in kinds:
                return event
            if kind in MILESTONES and kind not in skip:
                detail = event.get("error", kind)
                raise ReplayError(f"expected {kinds}, received {detail}")
        raise ReplayError(f"timed out waiting for {kinds}")

    def expect_quiet(self):
        deadline = monotonic() + 0.25
        while (event := self.recv(deadline)) is not None:
            require(event["type"] not in MILESTONES, f"unexpected event while waiting: {event}")

    def reject(self, kind, **fields):
        event_id = self.send(kind, **fields)
        error = self.expect("error")["error"]
        require(
            (error.get("type"), error.get("code"), error.get("event_id"))
            == ("invalid_request_error", "invalid_event", event_id),
            f"unexpected error for {kind} {event_id}: {error}",
        )


@contextmanager
def connect(args, events, *, vad, auto_response=True):
    socket = websocket.create_connection(args.url, timeout=args.timeout)
    try:
        wire = Wire(socket, args.timeout, events)
        settings = {
            "input_audio_format": "pcm16",
            "output_audio_format": "pcm16",
            "turn_detection": {"type": "server_vad"} if vad else None,
            "overlap_policy": "barge_in_on_speech",
            "extra_body": {
                "language": "zh", "turn_fallback_s": args.turn_fallback_s,
                "auto_response": auto_response,
            },
            "max_output_tokens": args.max_output_tokens,
        }
        if args.instructions is not None:
            settings["instructions"] = args.instructions
        wire.send("session.update", session=settings)
        event = wire.expect("session.created", "session.updated")
        wire.welcome = event
        session_id = identifier(event["session"], "id")
        if event["type"] == "session.created":
            updated = wire.expect("session.updated")["session"]
            require(identifier(updated, "id") == session_id, "session ID changed on update")
        yield wire, session_id
    finally:
        socket.close()


class AudioReply:
    def __init__(self, event):
        self.response_id = identifier(event["response"], "id")
        self.item_id = f"item_{self.response_id}"
        self.pcm = bytearray()
        self.first_audio_ms = None
        self.started = monotonic()

    def add(self, event):
        require(
            (event.get("response_id"), event.get("item_id")) == (self.response_id, self.item_id),
            "audio delta IDs do not match the active response",
        )
        require(
            (event.get("format"), event.get("sample_rate_hz")) == ("pcm16", OUTPUT_RATE),
            "audio delta must declare 24 kHz PCM16",
        )
        data = base64.b64decode(event["delta"], validate=True)
        require(data and len(data) % 2 == 0, "audio delta is empty or has a partial PCM16 sample")
        if self.first_audio_ms is None:
            self.first_audio_ms = (monotonic() - self.started) * 1000
        self.pcm.extend(data)

    def status(self, event):
        response = event["response"]
        require(response.get("id") == self.response_id, "response.done ID does not match response.created")
        return identifier(response, "status")

    def finish(self, wire):
        deadline = monotonic() + wire.timeout
        while (event := wire.expect(DELTA, DONE, deadline=deadline))["type"] == DELTA:
            self.add(event)
        require(self.status(event) == "completed", f"response did not complete: {event['response']}")
        return self.stats()

    def stats(self):
        require(self.pcm, "response contained no audio")
        samples = array("h")
        samples.frombytes(self.pcm)
        if sys.byteorder != "little":
            samples.byteswap()
        rms = math.sqrt(sum(sample * sample for sample in samples) / len(samples)) / 32768
        require(rms > 1 / 32768, "audio RMS must exceed one PCM16 quantization step")
        return {
            "response_id": self.response_id,
            "item_id": self.item_id,
            "sample_rate_hz": OUTPUT_RATE,
            "samples": len(samples),
            "duration_ms": len(samples) * 1000 / OUTPUT_RATE,
            "rms": rms,
            "peak": max(map(abs, samples)) / 32768,
            "pcm_sha256": hashlib.sha256(self.pcm).hexdigest(),
            "first_audio_ms_after_created": self.first_audio_ms,
        }

    def ack(self, wire):
        played_ms = len(self.pcm) * 1000 // (2 * OUTPUT_RATE)
        wire.send(
            "playback.ack",
            response_id=self.response_id,
            item_id=self.item_id,
            played_ms=played_ms,
            committed_ms=played_ms,
        )
        event = wire.expect(ACK)["event"]
        require(
            (event.get("response_id"), event.get("item_id"), event.get("played_ms"), event.get("committed_ms"))
            == (self.response_id, self.item_id, played_ms, played_ms),
            f"playback acknowledgment did not match the sent ledger: {event}",
        )


def manual(args, events, clip, _):
    with connect(args, events, vad=False) as (wire, session_id):
        wire.append(clip)
        wire.send("input_audio_buffer.commit", response_create=False)
        commit = wire.expect(COMMIT)
        wire.expect_quiet()
        wire.send("response.create")
        reply = AudioReply(wire.expect(CREATED))
        audio = reply.finish(wire)
        reply.ack(wire)
        wire.reject("response.cancel", response_id=reply.response_id)
        if args.pcm_output is not None:
            args.pcm_output.write_bytes(reply.pcm)
    return {"session_id": session_id, "input_item_id": identifier(commit, "item_id"), "audio": audio}


def silence_diagnostics(event):
    metadata = event["metadata"]
    for field in ("finished_probability", "backchannel_probability", "threshold"):
        value = metadata.get(field)
        require(type(value) in (int, float) and 0 <= value <= 1, f"invalid {field}: {metadata}")
    return metadata


def automatic(args, events, clip, _):
    with connect(args, events, vad=True) as (wire, session_id):
        wire.append(SILENCE * 3)
        wire.expect_quiet()
        wire.append(clip)
        wire.append(SILENCE * (args.tail_silence_ms // CHUNK_MS))
        started = wire.expect(START)
        start_ms = started.get("audio_start_ms")
        require(type(start_ms) is int and start_ms >= 0, f"invalid speech start: {started}")
        stopped = None
        listen = None
        input_item_id = None
        reply = None
        audio = None
        deadline = monotonic() + wire.timeout
        while stopped is None or (listen is None and audio is None):
            event = wire.expect(STOP, LISTEN, COMMIT, CREATED, DELTA, DONE, deadline=deadline)
            kind = event["type"]
            if kind == STOP:
                require(stopped is None, "duplicate speech_stopped")
                stopped = event.get("audio_end_ms")
                require(type(stopped) is int and stopped > start_ms, f"invalid speech end: {event}")
            elif kind == LISTEN:
                require(reply is None, "turn switched to listen after creating a response")
                listen = silence_diagnostics(event)
            elif kind == COMMIT:
                require(reply is None and input_item_id is None, "unexpected automatic commit")
                input_item_id = identifier(event, "item_id")
            elif kind == CREATED:
                require(reply is None, "multiple responses for one input turn")
                reply = AudioReply(event)
            else:
                require(reply is not None and audio is None, f"{kind} outside an active response")
                if kind == DELTA:
                    reply.add(event)
                else:
                    require(reply.status(event) == "completed", "automatic response failed")
                    audio = reply.stats()
        if reply is not None:
            if audio is None:
                audio = reply.finish(wire)
            reply.ack(wire)
    return {
        "session_id": session_id, "start_ms": start_ms, "end_ms": stopped,
        "input_item_id": input_item_id, "listen": listen, "audio": audio,
    }


def barge(args, events, clip, interrupt):
    with connect(args, events, vad=True, auto_response=False) as (wire, session_id):
        wire.append(clip)
        wire.send("input_audio_buffer.commit")
        started = wire.expect(START)
        stopped = wire.expect(STOP)
        committed = wire.expect(COMMIT)
        require(started["item_id"] == stopped["item_id"] == committed["item_id"],
                "early commit changed the active input item ID")
        reply = AudioReply(wire.expect(CREATED))
        reply.add(wire.expect(DELTA))
        # Keep the first response in the playback ledger while replaying real speech.
        wire.append(interrupt)
        start_ms = None
        decision = None
        terminal = None
        deadline = monotonic() + wire.timeout
        while decision is None or terminal is None:
            event = wire.expect(START, DELTA, DONE, OVERLAP, skip=(STOP, LISTEN), deadline=deadline)
            if event["type"] == START:
                require(start_ms is None, "duplicate speech_started during barge-in")
                start_ms = event.get("audio_start_ms")
                require(type(start_ms) is int and start_ms >= 0, f"invalid speech start: {event}")
            elif event["type"] == DELTA:
                require(terminal is None and decision is None, "old audio arrived after the barge-in")
                reply.add(event)
            elif event["type"] == DONE:
                require(terminal is None, "duplicate response.done")
                terminal = reply.status(event)
                require(
                    (decision is None and terminal == "completed")
                    or (decision is not None and terminal == "cancelled"),
                    f"unexpected barge-in response status: {event['response']}",
                )
                if terminal == "cancelled":
                    identifier(event["response"]["status_details"], "reason")
            else:
                require(decision is None and event.get("action") == "barge_in", f"unexpected overlap: {event}")
                require(start_ms is not None, "overlap decision arrived before the second speech_started")
                decision = event
                for field in ("response_id", "item_id"):
                    if field in event:
                        require(event[field] == getattr(reply, field), f"overlap {field} mismatch")
        wire.reject("response.cancel", response_id=reply.response_id)
        wire.reject(
            "playback.ack", response_id=reply.response_id, item_id=f"{reply.item_id}-stale",
            played_ms=0, committed_ms=0,
        )
        wire.send("input_audio_buffer.commit")
        resumed = wire.expect(COMMIT, skip=(START, STOP, LISTEN))
        require(identifier(resumed, "item_id") != reply.item_id, "second turn reused an assistant item ID")
        next_reply = AudioReply(wire.expect(CREATED))
        require(next_reply.response_id != reply.response_id, "second turn reused a response ID")
        next_audio = next_reply.finish(wire)
        next_reply.ack(wire)
        return {
            "session_id": session_id, "speech_start_ms": start_ms,
            "interrupted": reply.stats(), "prior_status": terminal,
            "next_audio": next_audio,
        }


def reconnect(args, events, _clip, _interrupt):
    ids = []
    for _ in range(2):
        attempt = {"events": []}
        events.append(attempt)
        with connect(args, attempt["events"], vad=False) as (_, session_id):
            attempt["connection"] = session_id
            ids.append(session_id)
    before, after = ids
    require(before != after, "reconnect reused the previous session ID")
    return {"previous_session_id": before, "session_id": after}


@contextmanager
def resume_socket(args, events, session_id, token, cursor):
    address = urlsplit(args.url)
    query = dict(parse_qsl(address.query, keep_blank_values=True))
    query["autostart"] = "0"
    url = address._replace(query=urlencode(query)).geturl()
    socket = websocket.create_connection(url, timeout=args.timeout)
    try:
        wire = Wire(socket, args.timeout, events)
        wire.send("session.resume", session_id=session_id, resume_token=token,
                  last_received_server_event_seq=cursor)
        yield wire
    finally:
        socket.close()


def require_closed(wire):
    wire.socket.settimeout(5)
    try:
        require(wire.socket.recv() == "", "expected the server to close the socket")
    except websocket.WebSocketConnectionClosedException:
        pass


def resume(args, events, clip, _interrupt):
    with ExitStack() as connections:
        original, session_id = connections.enter_context(connect(args, events, vad=False))
        welcome = original.welcome
        require(welcome["session"]["capabilities"].get("supports_session_resume") is True,
                "server does not advertise session resume")
        token = welcome["resume_token"]
        generation = welcome["attachment_generation"]

        def reject(credential, cursor, *, code=None, gap=False):
            with resume_socket(args, events, session_id, credential, cursor) as attempt:
                if gap:
                    answer = attempt.expect("session.resync_required")
                    require(answer.get("reason") == "journal_gap", "expected an explicit journal gap")
                else:
                    answer = attempt.expect("error")
                    require(answer.get("code") == code, f"expected {code} during resume")

        def attach(credential, cursor):
            nonlocal generation
            wire = connections.enter_context(resume_socket(args, events, session_id, credential, cursor))
            activation = wire.expect("session.resumed")
            generation += 1
            require(activation["session_id"] == activation["session"]["id"] == session_id,
                    "resume replaced the logical session")
            require(activation["attachment_generation"] == generation, "attachment generation did not advance")
            rotated = activation["resume_token"]
            require(rotated != credential, "resume did not rotate the token")
            return wire, rotated, activation["session"]

        cursor = original.events[-1]["server_event_seq"]
        original.append(clip)
        original.send("session.event_ack", server_event_seq=cursor)
        original.send("session.heartbeat")
        heartbeat = original.expect("session.heartbeat_ack")
        original.socket.shutdown()
        resumed, rotated, _ = attach(token, cursor)
        require(resumed.expect("session.heartbeat_ack") == heartbeat, "replayed heartbeat changed")
        reject(token, cursor, code="invalid_resume_token")
        reject(rotated, 0, gap=True)
        reject(rotated, heartbeat["server_event_seq"] + 1, code="session_resume_conflict")

        replaced_generation = generation
        active, rotated, _ = attach(rotated, heartbeat["server_event_seq"])
        replaced = resumed.expect("session.replaced")
        require(replaced["attachment_generation"] == replaced_generation, "wrong socket was replaced")
        require_closed(resumed)
        active.send("input_audio_buffer.commit")
        commit = active.expect(COMMIT)
        response = active.expect(CREATED)
        reply = AudioReply(response)
        first_audio = active.expect(DELTA)
        active.socket.shutdown()
        playback, rotated, session = attach(rotated, response["server_event_seq"])
        require(session["active_response_id"] == reply.response_id, "resume lost the active reply")
        replayed = playback.expect(DELTA)
        require(replayed == first_audio, "replayed audio or its event ID changed")
        reply.add(replayed)
        audio = reply.finish(playback)
        reply.ack(playback)
        if args.pcm_output is not None:
            args.pcm_output.write_bytes(reply.pcm)
        cursor = playback.events[-1]["server_event_seq"]
        playback.send("session.close")
        playback.expect("session.closed")
        require_closed(playback)
        reject(rotated, cursor, code="session_resume_expired")

    with connect(args, events, vad=False) as (idle, idle_id):
        idle_token = idle.welcome["resume_token"]
        idle_cursor = idle.events[-1]["server_event_seq"]
        idle.socket.shutdown()
    sleep(31)
    with resume_socket(args, events, idle_id, idle_token, idle_cursor) as attempt:
        require(attempt.expect("error").get("code") == "session_resume_expired",
                "detached session survived its disconnect grace")
    return {
        "session_id": session_id, "input_item_id": commit["item_id"], "audio": audio,
        "attachment_generation": generation, "replayed_audio_sequence": replayed["server_event_seq"],
        "exact_audio_replay": True, "detached_session_expired": True,
    }


def backchannel_resume(args, events, clip, interrupt):
    transcript_done = "response.output_audio_transcript.done"
    with ExitStack() as connections:
        wire, session_id = connections.enter_context(connect(args, events, vad=True, auto_response=False))
        token = wire.welcome["resume_token"]
        generation = wire.welcome["attachment_generation"]
        wire.append(clip)
        wire.send("input_audio_buffer.commit")
        wire.expect(COMMIT, skip=(START, STOP))
        original = AudioReply(wire.expect(CREATED))
        while len(original.pcm) < OUTPUT_RATE * 2 * 520 // 1000:
            original.add(wire.expect(DELTA))
        heard_ms = len(original.pcm) * 1000 // (2 * OUTPUT_RATE)
        wire.send("playback.ack", response_id=original.response_id, item_id=original.item_id,
                  played_ms=heard_ms, committed_ms=heard_ms)
        require(wire.expect(ACK, skip=(DELTA,))["event"]["committed_ms"] == heard_ms,
                "initial playback prefix was not acknowledged")
        wire.send("session.update", session={"extra_body": {"auto_response": True}, "max_output_tokens": 5})
        wire.expect("session.updated", skip=(DELTA,))
        wire.append(interrupt)
        wire.append(SILENCE * (args.tail_silence_ms // CHUNK_MS))
        decision = wire.expect(OVERLAP, skip=(START, STOP, DELTA))
        require(decision["action"] == "barge_in", "the interjection did not interrupt playback")
        prefix = wire.expect(transcript_done, skip=(START, STOP))["transcript"]
        require(0 < len(prefix) <= heard_ms * 6 // 1000, "cancelled transcript exceeds the heard prefix")
        require(original.status(wire.expect(DONE, skip=(START, STOP))) == "cancelled",
                "the interrupted response did not cancel")
        event = wire.expect(CREATED, skip=(START, STOP, LISTEN, COMMIT))
        metadata = event["response"].get("metadata", {})
        require(metadata.get("reason") == "backchannel" and metadata.get("continued_response_id") == original.response_id,
                "the next response did not continue the interrupted reply")
        continuation = AudioReply(event)
        require(continuation.response_id != original.response_id, "the continuation reused the original response ID")
        first_audio = wire.expect(DELTA)
        cursor = first_audio["server_event_seq"] - 1
        wire.socket.shutdown()

        resume_event_index = len(events)
        wire = connections.enter_context(resume_socket(args, events, session_id, token, cursor))
        resumed = wire.expect("session.resumed")
        require(resumed["session_id"] == resumed["session"]["id"] == session_id
                and resumed["session"]["turn_id"] == 2, "resume lost the session or its current turn")
        require(resumed["attachment_generation"] == generation + 1 and resumed["resume_token"] != token,
                "resume did not rotate the attachment and credential")
        active_response = resumed["session"].get("active_response_id")
        require(active_response in (None, continuation.response_id), "resume reported a different active response")
        replayed = wire.expect(DELTA)
        require(replayed == first_audio, "the first continuation audio frame changed on replay")
        continuation.add(replayed)
        continued_audio = continuation.finish(wire)
        continuation.ack(wire)
        wire.send("playback.ack", response_id=original.response_id, item_id=original.item_id,
                  played_ms=heard_ms, committed_ms=heard_ms)
        previous = wire.expect(ACK)["event"]
        require((previous["response_id"], previous["item_id"], previous["committed_ms"])
                == (original.response_id, original.item_id, heard_ms),
                "resume lost the original playback ledger")

        wire.send("session.update", session={"extra_body": {"auto_response": False},
                                             "instructions": "只回答：好。", "max_output_tokens": 3})
        wire.expect("session.updated")
        wire.append(clip)
        wire.send("input_audio_buffer.commit")
        wire.expect(COMMIT, skip=(START, STOP))
        last = AudioReply(wire.expect(CREATED))
        require(last.response_id not in (original.response_id, continuation.response_id),
                "the next turn reused an earlier response ID")
        final_audio = last.finish(wire)
        last.ack(wire)
        wire.send("session.close")
        wire.expect("session.closed")
        require_closed(wire)
        sequences = [row["server_event_seq"] for row in events[resume_event_index:]
                     if row["direction"] == "recv" and "server_event_seq" in row]
        require(sequences == list(range(cursor + 1, sequences[-1] + 1)),
                "resumed stream contained a duplicate or missing sequence")
    return {
        "session_id": session_id, "heard_ms": heard_ms, "cancelled_prefix": prefix,
        "continued_audio": continued_audio, "next_turn_audio": final_audio,
        "attachment_generation": resumed["attachment_generation"],
        "active_continuation_on_resume": active_response == continuation.response_id,
        "replayed_audio_sequence": replayed["server_event_seq"],
        "exact_audio_replay": True, "original_playback_acknowledged_after_resume": True,
    }


def check_private_draft_event(event):
    kind = event["type"]
    require(kind == LISTEN or not kind.startswith("response."), f"draft sent {kind} before approval")
    require(kind != "error", f"server error before approval: {event.get('error')}")
    if kind == LISTEN:
        require(event["metadata"]["reason"] == "turn_check", "turn check failed")


def wait_for_draft(wire, log_path, session_id, marker):
    deadline = monotonic() + wire.timeout
    with log_path.open() as trace:
        while monotonic() < deadline:
            for line in trace:
                if marker in line and f"session={session_id}" in line:
                    return line.strip()
            event = wire.recv(min(deadline, monotonic() + 0.25))
            if event is not None:
                check_private_draft_event(event)
    raise ReplayError(f"timed out waiting for {marker}")


def speculative(args, events, clip, _):
    with connect(args, events, vad=True) as (wire, session_id):
        wire.append(clip)
        wire.append(SILENCE * 6)
        score = wire.expect(LISTEN, skip=(START, STOP))["metadata"]
        require(score["reason"] == "turn_check", "initial turn check failed")
        result = {"session_id": session_id, "initial_score": score}
        if args.speculative_log is not None:
            result["private_pcm_ready"] = wait_for_draft(
                wire, args.speculative_log, session_id, "Sophon realtime draft PCM ready",
            )
        deadline = monotonic() + 0.25
        while (event := wire.recv(deadline)) is not None:
            check_private_draft_event(event)
        for event in events:
            if event["direction"] == "recv":
                check_private_draft_event(event)

        wire.append(SILENCE * 24)
        commit = wire.expect(COMMIT, skip=(LISTEN, START, STOP))
        reply = AudioReply(wire.expect(CREATED))
        result["audio"] = reply.finish(wire)
        reply.ack(wire)
        if args.pcm_output:
            args.pcm_output.write_bytes(reply.pcm)
        result["committed_input"] = commit["item_id"]
        return result


def speculative_discard(args, events, clip, interruption):
    with connect(args, events, vad=True) as (wire, session_id):
        wire.append(clip)
        wire.append(SILENCE * 6)
        log_path = args.speculative_log
        wait_for_draft(wire, log_path, session_id, "Sophon realtime draft inference started")
        wire.append(interruption[:12_800])
        dropped = wait_for_draft(wire, log_path, session_id, "Sophon realtime draft discarded")
        wire.send("input_audio_buffer.clear")
        wire.expect("input_audio_buffer.cleared", skip=(LISTEN, START, STOP))
        finished = wait_for_draft(wire, log_path, session_id, "Sophon realtime draft inference finished")
        require("cancelled=true" in finished, "stale draft worker did not observe cancellation")
        wire.send("session.heartbeat")
        wire.expect("session.heartbeat_ack", skip=(LISTEN, START, STOP))
        for event in events:
            if event["direction"] == "recv":
                check_private_draft_event(event)
        return {"session_id": session_id, "discarded": dropped, "cancelled": finished}


def main():
    scenarios = {"manual": manual, "auto": automatic, "barge": barge, "reconnect": reconnect}
    default_scenarios = tuple(scenarios)
    scenarios.update(resume=resume, backchannel_resume=backchannel_resume,
                     speculative=speculative, speculative_discard=speculative_discard)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="ws://127.0.0.1:8000/v1/realtime")
    parser.add_argument("--scenario", choices=(*scenarios, "all"), default="all")
    parser.add_argument("--wav", type=Path, help="mono 16 kHz PCM16 spoken fixture")
    parser.add_argument("--barge-wav", type=Path, help="second spoken fixture, defaulting to --wav")
    parser.add_argument("--max-output-tokens", type=int, default=32)
    parser.add_argument("--instructions", help="override the session system instructions")
    parser.add_argument("--pcm-output", type=Path, help="save the reply as 24 kHz PCM16")
    parser.add_argument("--speculative-log", type=Path, help="realtime server's debug log with speculation enabled")
    parser.add_argument("--turn-fallback-s", type=float, default=3.0)
    parser.add_argument("--tail-silence-ms", type=int, default=900)
    parser.add_argument("--timeout", type=float, default=180.0, help="seconds per protocol phase")
    args = parser.parse_args()
    if args.pcm_output is not None and args.scenario not in ("manual", "resume", "speculative", "all"):
        parser.error("--pcm-output requires the manual, resume or speculative scenario")
    if args.scenario == "speculative_discard" and args.speculative_log is None:
        parser.error("speculative_discard requires --speculative-log")
    if args.scenario == "backchannel_resume" and args.barge_wav is None:
        parser.error("backchannel_resume requires --barge-wav with a short interjection")
    if args.scenario != "reconnect" and args.wav is None:
        parser.error("--wav is required for speech scenarios")
    if args.tail_silence_ms < CHUNK_MS or args.tail_silence_ms % CHUNK_MS:
        parser.error("--tail-silence-ms must be a positive multiple of 100")
    if (
        not math.isfinite(args.timeout) or args.timeout <= 0
        or not math.isfinite(args.turn_fallback_s) or args.turn_fallback_s <= 0
        or args.max_output_tokens <= 0
    ):
        parser.error("timeouts and max-output-tokens must be positive")
    try:
        clip = read_pcm(args.wav) if args.wav else b""
        interrupt = read_pcm(args.barge_wav) if args.barge_wav else clip
    except (ReplayError, OSError, EOFError, wave.Error) as error:
        parser.error(str(error))
    report = {}
    selected = default_scenarios if args.scenario == "all" else (args.scenario,)
    for name in selected:
        events = []
        result = {"events": events}
        try:
            result.update(scenarios[name](args, events, clip, interrupt), status="passed")
        except (ReplayError, websocket.WebSocketException, OSError, ValueError, KeyError) as error:
            result.update(status="failed", error=str(error))
        report[name] = result
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if all(result["status"] == "passed" for result in report.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
