"""Small deterministic inputs shared by the Transformers and RMI runners."""

import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

PROMPTS = {
    "text": "  机械臂 A\tCafe\u0301 🤖\nReply with exactly: 1 2 3  ",
    "image": "What color is this image? Answer in one English word.",
    "pair": "What are the two colors in order? Answer with just the two English color names.",
    "video": "Which direction does the red square move? Answer with only left or right.",
}
DEFAULT_KINDS = list(PROMPTS)
VIDEO_KINDS = ("video", "segment")
PROMPTS["count"] = (
    "List the integers from 1 through 64 in order. "
    "Separate them with a comma and a space. Output only the list."
)
PROMPTS["segment"] = (
    "Divide the video into consecutive subtasks. For each one, "
    "return start_s, end_s, and a brief action description. "
    "Use seconds and return a JSON array."
)
for kind in ("placed", "removed"):
    PROMPTS[kind] = (
        "Goal: put the red block inside the blue box. The images show the initial and current states. "
        "Is the block inside the box now? Answer only yes or no."
    )


def token_limit(kind):
    return {"segment": 64, "count": 128}.get(kind, 4)


def fixtures(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    red, blue, clip = [directory / name for name in ("red.png", "blue.png", "move.mp4")]
    Image.new("RGB", (64, 64), "red").save(red)
    Image.new("RGB", (96, 64), "blue").save(blue)
    # Opposite orders of the same two views, both requiring a spatial resize.
    views = []
    for x in (24, 138):
        frame = Image.new("RGB", (209, 142), "white")
        draw = ImageDraw.Draw(frame)
        draw.rectangle([100, 12, 201, 128], outline="blue", width=8)
        draw.rectangle([x, 54, x + 31, 85], fill="red")
        path = directory / f"block-{x}.png"
        frame.save(path)
        views.append(path)
    frames = []
    for i in range(8):
        frame = Image.new("RGB", (128, 64), "white")
        x = 6 + i * 12
        ImageDraw.Draw(frame).rectangle([x, 16, x + 31, 47], fill="red")
        frames.append(frame.tobytes())
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "128x64",
            "-r",
            "4",
            "-i",
            "-",
            "-c:v",
            "libx264rgb",
            "-crf",
            "0",
            "-threads",
            "1",
            str(clip),
        ],
        input=b"".join(frames),
        check=True,
    )
    return {
        "text": [],
        "count": [],
        "image": [red],
        "pair": [red, blue],
        **{kind: [clip] for kind in VIDEO_KINDS},
        "placed": views,
        "removed": views[::-1],
    }
