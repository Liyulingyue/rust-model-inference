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
    parser.add_argument("--streaming", action="store_true", help="replay the two multi-chunk examples")
    args = parser.parse_args()
    out = args.directory
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    cases = []
    samples = [
        ("hello", "zh2en", "你好，世界！", [], "Hello, world!"),
        ("morning", "en2zh", "Good morning.", [], "早上好。"),
        ("wait", "zh2en", "我", [], "I"),
        ("mixed", "zh2en", "  今天\t20°C，试用 Rust-1.90！\n🦀 ", [["你好", "Hello"]], None),
        ("english", "en2zh", "I'm here!  What's next?", [["We started.", "开始了。"]], None),
    ]
    if args.streaming:
        first = ["这个方法的核心思想是", "The core idea of this method is"]
        train = "The train to Shanghai"
        samples = [
            ("method", "zh2en", first[0], [], first[1]),
            ("method_next", "zh2en", "把一个大问题分成几个小问题。", [first],
             "to break down a big problem into several smaller ones."),
            ("train_wait", "en2zh", train, [], ""),
            ("train", "en2zh", train + " leaves at 8:30 tomorrow morning.", [], "开往上海的火车明天早上八点半发车。"),
        ]
    for name, direction, source, history, continuation in samples:
        prefix = "".join(f"{s}¦{t}§" for s, t in history)
        user = build_user_message(direction, prefix, source)
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        # None checks tokenization only. An empty response is an actual WAIT (EOS).
        replay = []
        if continuation is not None:
            replay = tokenizer.encode(continuation, add_special_tokens=False)
            replay.append(tokenizer.eos_token_id)
        cases.append(dict(name=name, direction=direction, source=source, history=history,
                          prompt=prompt, ids=ids, replay=replay))
        (out / f"{name}.txt").write_text(prompt, encoding="utf-8")
        (out / f"{name}.ids").write_text(" ".join(map(str, replay)), encoding="utf-8")
    (out / "cases.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
