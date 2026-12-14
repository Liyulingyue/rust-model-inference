#!/usr/bin/env python3
"""Verify MiniCPM5 XML tool calls through the real HTTP server."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


NAME = "catalog_lookup"
ARGUMENTS = {"item": "apple"}
RETURNED_VALUE = "CERULEAN-42"
TOOLS = [{"type": "function", "function": {
    "name": NAME, "description": "Look up one fruit in the local toy catalog.",
    "parameters": {"type": "object", "properties": {"item": {"type": "string"}},
                   "required": ["item"]},
}}]
MESSAGES = [{"role": "user", "content": (
    "Call catalog_lookup with item apple. After the tool replies, write only its exact value."
)}]
ENDPOINT = "/v1/chat/completions"


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


@contextmanager
def server(args):
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    command = [args.server, "--model", args.model, "--host", "127.0.0.1", "--port", str(port),
               "--threads", str(args.threads), "--compute", args.compute, "--kv-cache", args.kv,
               "--max-context", "512"]
    save(args.output / "server-command.json", list(map(str, command)))
    trace = args.output / "server-trace.jsonl"
    env = {**os.environ, "RMI_PARITY_TRACE": str(trace.resolve()),
           "RMI_PARITY_FILTER": "minicpm5_moe.prompt_ids,minicpm5_moe.generated_id"}
    with (args.output / "server.log").open("w", encoding="utf-8") as log, subprocess.Popen(
        command, stdout=log, stderr=subprocess.STDOUT, env=env,
    ) as proc:
        try:
            start = time.monotonic()
            while proc.poll() is None and time.monotonic() - start < 120:
                try:
                    with urlopen(base + "/v1/models", timeout=2):
                        break
                except (URLError, TimeoutError):
                    time.sleep(0.25)
            else:
                raise RuntimeError(f"Server startup failed. See {args.output / 'server.log'}")
            yield base
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def post(base, payload):
    request = Request(base + ENDPOINT, data=json.dumps(payload).encode("utf-8"),
                      headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=360) as wire:
            return wire.read().decode("utf-8")
    except HTTPError as error:
        with error:
            body = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{ENDPOINT} returned {error.code}: {body}") from error


def parse_stream(text, finish_reason):
    call = None
    content = []
    arguments = []
    finishes = []
    done = False
    usage = None
    for line in text.splitlines():
        if not line.startswith("data: "):
            continue
        if done:
            raise ValueError("Received data after the SSE terminator")
        if line == "data: [DONE]":
            done = True
            continue
        event = json.loads(line[6:])
        if "error" in event:
            raise ValueError(event["error"])
        if event.get("usage") is not None:
            if usage is not None:
                raise ValueError("Repeated SSE usage")
            usage = event["usage"]
        for choice in event["choices"]:
            delta = choice["delta"]
            content.append(delta.get("content") or "")
            if choice["finish_reason"] is not None:
                finishes.append(choice["finish_reason"])
            for tool in delta.get("tool_calls", []):
                if tool["index"] != 0:
                    raise ValueError("Expected one tool call in the stream")
                if "id" in tool:
                    if call is not None or not tool["id"] or tool["type"] != "function":
                        raise ValueError("Invalid SSE tool start")
                    call = tool
                if call is None:
                    raise ValueError("SSE tool arguments precede tool start")
                arguments.append(tool["function"].get("arguments", ""))
    if not done or finishes != [finish_reason] or usage is None:
        raise ValueError(f"Incomplete SSE response or unexpected finish: {finishes}")
    message = {"role": "assistant", "content": "".join(content)}
    if call:
        message["content"] = message["content"] or None
        message["tool_calls"] = [{"id": call["id"], "type": call["type"], "function": {
            "name": call["function"]["name"], "arguments": "".join(arguments),
        }}]
    return message, usage


def read_stream(base, request, output, finish_reason):
    request = {**request, "stream": True, "stream_options": {"include_usage": True}}
    text = post(base, request)
    output.write_text(text, encoding="utf-8")
    return parse_stream(text, finish_reason)


def verify_call(message):
    if any(tag in (message["content"] or "") for tag in ("<function", "</function>", "<param", "</param>")):
        raise ValueError(f"XML appeared as assistant text: {message}")
    call, = message["tool_calls"]
    function = call["function"]
    if call["type"] != "function" or not call["id"] or (
        function["name"], json.loads(function["arguments"])
    ) != (NAME, ARGUMENTS):
        raise ValueError(f"Unexpected function call: {call}")
    return call["id"]


def continuation(request, message, call_id):
    result = {"role": "tool", "tool_call_id": call_id, "content": RETURNED_VALUE}
    messages = [*request["messages"], message, result]
    return {**request, "messages": messages, "tool_choice": "none", "max_tokens": 48}


def verify_continuation(message):
    if message.get("tool_calls") or (message.get("content") or "").strip() != RETURNED_VALUE:
        raise ValueError(f"Expected the fixed tool result in the reply: {message}")


def smoke(args):
    request = {"messages": MESSAGES, "tools": TOOLS, "temperature": 0,
               "max_tokens": 96, "enable_thinking": False}
    with server(args) as base:
        if args.resume_from:
            request = json.loads((args.resume_from / "chat-request.json").read_text(encoding="utf-8"))
            response = json.loads((args.resume_from / "chat-response.json").read_text(encoding="utf-8"))
            events = (args.resume_from / "chat-sse.txt").read_text(encoding="utf-8")
        else:
            response = json.loads(post(base, request))
            events = post(base, {**request, "stream": True, "stream_options": {"include_usage": True}})
        save(args.output / "chat-request.json", request)
        save(args.output / "chat-response.json", response)
        (args.output / "chat-sse.txt").write_text(events, encoding="utf-8")
        choice, = response["choices"]
        message = choice["message"]
        if choice["finish_reason"] != "tool_calls":
            raise ValueError(f"Expected a structured tool call: {choice}")
        call_id = verify_call(message)
        print(f"JSON tool call passed: {response['usage']}", flush=True)

        streamed, usage = parse_stream(events, "tool_calls")
        stream_id = verify_call(streamed)
        if streamed["content"] != message["content"] or usage != response["usage"]:
            raise ValueError("SSE content or usage differs from non-streaming output")
        print(f"SSE tool call passed: {usage}", flush=True)

        # Supply a fixed value under the returned call ID, as an API client would.
        next_json = continuation(request, message, call_id)
        save(args.output / "continuation-request.json", next_json)
        followup = json.loads(post(base, next_json))
        save(args.output / "continuation-response.json", followup)
        choice, = followup["choices"]
        if choice["finish_reason"] != "stop":
            raise ValueError(f"Expected an ordinary answer after the tool result: {choice}")
        verify_continuation(choice["message"])
        print(f"JSON tool-result round trip passed: {followup['usage']}", flush=True)

        next_stream = continuation(request, streamed, stream_id)
        save(args.output / "continuation-sse-request.json", next_stream)
        streamed, usage = read_stream(base, next_stream, args.output / "continuation-sse.txt", "stop")
        verify_continuation(streamed)
        if streamed != choice["message"] or usage != followup["usage"]:
            raise ValueError("SSE continuation differs from non-streaming output")
        print(f"SSE tool-result round trip passed: {usage}", flush=True)
    save(args.output / "summary.json", {"model": args.model.name, "compute": args.compute, "kv": args.kv,
         "chat_json": "pass", "chat_sse": "pass", "tool_result_json": "pass", "tool_result_sse": "pass",
         "first_turn_from": str(args.resume_from) if args.resume_from else None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path, help="New directory for HTTP requests, responses and logs")
    parser.add_argument("--server", type=Path, default=Path("target/release-fast/rust-model-server"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--compute", choices=["cpu", "auto", "vulkan"], default="cpu")
    parser.add_argument("--kv", choices=["f32", "f16"], default="f32")
    parser.add_argument("--resume-from", type=Path, help="Reuse first-turn JSON and SSE from a previous run")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    smoke(args)


if __name__ == "__main__":
    main()
