"""The parts of the Iris export contract that do not need a tensor library.

The digest check, the atomic publish and the component naming are the rules a
broken release or a half-written bundle would break, so they live here where a
test can reach them without installing a framework.
"""
import hashlib
import os
import tempfile
from pathlib import Path

DIGESTS = {
    "config.json": "153a2ec75b8fba6a1038a7443a929cf17549adfec0008371bba66c1797f130dd",
    "diffusion_pytorch_model.safetensors": "b703b8413cb973a456211258c85f706b8d2e63b41ed86cb6fd11f3aed2079f97",
    "models_t5_umt5-xxl-enc-bf16.pth": "7cace0da2b446bbbbc57d031ab6cf163a3d59b366da94e5afe36745b746fd81d",
    "Wan2.2_VAE.pth": "20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36",
    "taew2_2.pth": "d053e216ca50e2bb837bbcd79b85f0366bea00e5938025572382a773b74c559a",
    "FantasyDecoder/model.pt": "4a1ddda36b4dc3e26f321c816f082920586c7677f43c0c11b876dd61ef899fb8",
    "google/umt5-xxl/tokenizer.json": "6e197b4d3dbd71da14b4eb255f4fa91c9c1f2068b20a2de2472967ca3d22602b",
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified(root, name):
    """Return the release file, refusing one that is not the pinned release."""
    path = root / name
    if sha256(path) != DIGESTS[name]:
        raise ValueError(f"{path}: SHA-256 differs from the Iris release")
    return path


def write_atomically(output, write):
    """Publish a GGUF through a temporary file, so a failed export leaves nothing."""
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=f".{output.name}.", dir=output.parent)
    os.close(fd)
    temp = Path(temp)
    try:
        write(temp)
        output.hardlink_to(temp)
    finally:
        temp.unlink(missing_ok=True)


def component_tensors(state, prefix):
    """Yield the (GGUF name, tensor) pairs one component checkpoint contributes.

    The TAE bundle keeps only the decoder weights, the Wan VAE names its skip
    projection `.shortcut.` while the shared loader expects
    `.residual.shortcut.`, and the Fantasy bundle stores its weights below a
    `model` entry.
    """
    if prefix == "iris.fantasy.":
        state = state["model"]
    for name, tensor in sorted(state.items()):
        if prefix == "iris.tae." and not name.startswith("decoder."):
            continue
        if prefix == "dreamx.video_vae.":
            name = name.replace(".shortcut.", ".residual.shortcut.")
        yield prefix + name, tensor
