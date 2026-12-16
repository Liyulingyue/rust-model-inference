"""Deterministic requests shared by the official and native runners."""
import wave

import numpy as np


CASES = {
    "plain": {"input": "你好，世界！"},
    "reference": {"input": "Welcome!", "instruction": "轻快地", "reference": "ref.wav"},
    "continuation": {"input": " again.", "prompt": "prompt.wav", "prompt_text": "Hello"},
    "combined": {
        "input": "  你好\t世界！  ",
        "reference": "ref.wav",
        "prompt": "prompt.wav",
        "prompt_text": "早上好，",
    },
    "natural": {"input": "你好。", "steps": 10, "max_tokens": 28},
    "greeting": {"input": "你好，欢迎使用语音合成。", "steps": 10, "max_tokens": 4096},
    "journey": {
        "input": "清晨，我们沿着河边的小路慢慢走，远处的山和桥都笼罩在薄雾中。",
        "steps": 10, "max_tokens": 4096, "seed": 321,
    },
}
DEFAULTS = {"steps": 3, "max_tokens": 2, "seed": 123, "cfg_scale": 2.0}
TOKENIZER_CASES = [
    "你好世界", "  café\t\n你好\u00a0\u202f界   ", "你好，VoxCPM2! 🐈",
    "<|speaker_id|>你好", "<|audio_start|>", "<|ref_audio_start|>",
    "<|audio_prompt_start|>", "<|audio_prompt_end|>", "<s>中🙂</s>", "e\u0301é𠀀",
]


def write_inputs(directory):
    directory.mkdir(exist_ok=True, parents=True)
    for name, length, freq in [("ref.wav", 3591, 231), ("prompt.wav", 2157, 173)]:
        time = np.arange(length, dtype=np.float64) / 16000
        samples = np.sin(2 * np.pi * (freq + 21 * time) * time) * np.hanning(length)
        with wave.open(str(directory / name), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            f.writeframes((samples * 8000).astype("<i2").tobytes())
