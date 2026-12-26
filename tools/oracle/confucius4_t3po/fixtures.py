"""Create offline, fixed-history probes with Youdao's Python package on PYTHONPATH."""
import argparse
import json
from pathlib import Path

from inference.prompts import SYSTEM_PROMPT, build_user_message
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    out = args.directory
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    cases = []
    for name, direction, source, history, continuation in [
        ("hello", "zh2en", "你好，世界！", [], "Hello, world!"),
        ("morning", "en2zh", "Good morning.", [], "早上好。"),
        ("wait", "zh2en", "我", [], "I"),
        ("mixed", "zh2en", "  今天\t20°C，试用 Rust-1.90！\n🦀 ", [["你好", "Hello"]], ""),
        ("english", "en2zh", "I'm here!  What's next?", [["We started.", "开始了。"]], ""),
    ]:
        prefix = "".join(f"{s}¦{t}§" for s, t in history)
        user = build_user_message(direction, prefix, source)
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        replay = tokenizer.encode(continuation, add_special_tokens=False)
        if replay:
            replay.append(tokenizer.eos_token_id)
        cases.append(dict(name=name, direction=direction, source=source, history=history,
                          prompt=prompt, ids=ids, replay=replay))
        (out / f"{name}.txt").write_text(prompt, encoding="utf-8")
        (out / f"{name}.ids").write_text(" ".join(map(str, replay)), encoding="utf-8")
    (out / "cases.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
