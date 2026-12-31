"""Compare Qwen3VLProcessor 4.57.6 with CLI and HTTP template selection."""

import argparse
import base64
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image
from transformers import Qwen3VLProcessor

from verify import BIN, IMAGE, TEXT, VIDEO, request, run, serve


def check_tools(processor, template, model, work, url):
    spec = {"type": "function", "function": {
        "name": "lookup", "description": "Find a color.",
        "parameters": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]},
    }}
    user = {"role": "user", "content": "Look up the color for A."}
    image = {"role": "user", "content": [
        {"type": "text", "text": "Here"}, {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "Which color?"},
    ]}
    assistant = {"role": "assistant", "content": "", "tool_calls": [{
        "type": "function", "id": "tool1", "function": {"name": "lookup", "arguments": {"key": "A"}},
    }]}
    history = [user, assistant, {"role": "tool", "tool_call_id": "tool1", "content": "red"}]
    bodies, prompts = [], {}
    for kind, turns, tools in (("text", [user], [spec]), ("image", [image], [spec]),
                               ("history", history, [spec]), ("history_only", history, [])):
        for mode in ("default", "thinking", "no-thinking"):
            kwargs = {} if mode == "default" else {"enable_thinking": mode == "thinking"}
            prompts[kind + "/" + mode] = processor.tokenizer.apply_chat_template(
                turns, chat_template=template, tools=tools, tokenize=True, add_generation_prompt=True, **kwargs,
            )
            # OpenAI chat requests carry function arguments as serialized JSON.
            messages = json.loads(json.dumps(turns))
            if turns is history:
                call = messages[1]["tool_calls"][0]["function"]
                call["arguments"] = json.dumps(call["arguments"])
            bodies.append({"messages": messages, "tools": tools, **kwargs})
    path = work / "tool-requests.json"
    path.write_text(json.dumps(bodies))
    raw = run(["target/uni-probe-full", model, path], work / "template-tools.log")
    for (name, expected), line in zip(prompts.items(), raw.splitlines(), strict=True):
        actual = json.loads(line)
        assert actual == expected, (name, processor.tokenizer.decode(actual), processor.tokenizer.decode(expected))
    return prompts


def check(source, model, work):
    processor = Qwen3VLProcessor.from_pretrained(source, local_files_only=True)
    template = (source / "chat_template.jinja").read_text()

    def render(content, **kwargs):
        return processor.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], chat_template=template,
            tokenize=False, add_generation_prompt=True, **kwargs,
        )

    oracle = json.loads((work / "report.json").read_text())["oracle"]
    ids = {}
    mmproj = model.with_name("mmproj-" + model.name)
    common = ["--model", model, "--threads", "8", "--compute", "cpu", "--max-context", "512"]
    cli = [BIN / "rust-model-inference", *common, "--max-tokens", "1", "--temp", "0"]
    picture = work / "red.png"
    url = "data:image/png;base64," + base64.b64encode(picture.read_bytes()).decode()
    media = [{"type": "image"}, {"type": "text", "text": IMAGE}]
    content = [{"type": "image_url", "image_url": {"url": url}}, media[1]]
    ids["tools"] = check_tools(processor, template, model, work, url)
    ids["http"] = {}
    with serve(common, mmproj, work, "template") as (base, model_id):
        for flag in ("default", "thinking", "no-thinking"):
            kwargs = {} if flag == "default" else {"enable_thinking": flag == "thinking"}
            options = [] if not kwargs else ["--" + flag]
            counts = ids["http"][flag] = []
            for kind in ("text", "image"):
                is_image = kind == "image"
                prompt = IMAGE if is_image else "你好!"
                args = ["--image", picture, "--mmproj", mmproj] if is_image else []
                log = work / f"template-{kind}-{flag}.log"
                out = run([*cli, "--prompt", prompt, *args, *options], log)
                reply = out.split("--- Generation ---\n")[1].split("\n--- End ---")[0]
                actual = json.loads(re.search(r"\[RUST_TOKENS\].*ids=(\[.*\])", log.read_text())[1])
                text = render(media if is_image else prompt, **kwargs)
                expected = processor.tokenizer.encode(text, add_special_tokens=False)
                counts.append(len(expected))
                if is_image:
                    inputs = processor(text=text, images=[Image.open(picture)], return_tensors="pt")
                    expected = inputs.input_ids[0].tolist()
                else:
                    ids[flag] = actual
                assert actual == expected, (kind, flag, expected, actual)
                response = request(base + "chat/completions", {
                    "model": model_id, "temperature": 0, "max_tokens": 1, **kwargs,
                    "messages": [{"role": "user", "content": content if is_image else prompt}],
                })
                assert response["usage"]["prompt_tokens"] == counts[-1], (kind, flag, response)
                assert response["choices"][0]["message"]["content"] == reply, (kind, flag, reply, response)

    assert processor.tokenizer.encode(render(TEXT, enable_thinking=False), add_special_tokens=False) == oracle["prompt"]
    frames = np.fromfile(work / "video.rgb", dtype=np.uint8).reshape(4, 96, 96, 3)
    for kind, prompt, media in (
        ("image", IMAGE, {"images": [Image.open(work / "red.png")]}),
        ("video", VIDEO, {"videos": [frames], "do_sample_frames": True,
                          "video_metadata": [{"total_num_frames": 4, "fps": 2.0}]}),
    ):
        text = render([{"type": kind}, {"type": "text", "text": prompt}], enable_thinking=False)
        inputs = processor(text=text, **media, return_tensors="pt")
        assert inputs["input_ids"][0].tolist() == oracle[kind + "_prompt"]
        ids[kind] = inputs[kind + "_grid_thw"].tolist()

    # The 2 fps fixture alone cannot distinguish sampled timestamps from fixed offsets.
    cli.extend(["--prompt", "你好!"])
    for fps in (1, 4):
        clip = work / f"five-{fps}.mp4"
        run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
             f"color=c=red:s=96x96:r={fps}", "-frames:v", "5", "-c:v", "libx264", clip],
            clip.with_suffix(".ffmpeg.log"))
        log = clip.with_suffix(".log")
        run([*cli, "--no-thinking", "--video", clip, "--mmproj", mmproj], log)
        raw = np.zeros((5, 96, 96, 3), dtype=np.uint8)
        text = render([{"type": "video"}, {"type": "text", "text": "你好!"}], enable_thinking=False)
        inputs = processor(text=text, videos=[raw], do_sample_frames=True, return_tensors="pt",
                           video_metadata=[{"total_num_frames": 5, "fps": float(fps)}])
        actual = json.loads(re.search(r"\[RUST_TOKENS\].*ids=(\[.*\])", log.read_text())[1])
        assert actual == inputs["input_ids"][0].tolist()
        ids[clip.stem] = actual
    (work / "templates.json").write_text(json.dumps(ids, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "model", "work"):
        parser.add_argument(key, type=Path)
    check(**vars(parser.parse_args()))
