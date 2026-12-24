"""The upstream's drafter reduction, transcribed.

    python tools/oracle/ace_music/drafter_reduce.py \
        --checkpoint models/ACE-Music-V1-Flash --quant bf16 --dump /tmp/drafter_ref.bin

The upstream prepares the DSpark draft before it serves the model
(``acemusic/backend/pytorch/lm_reduce_drafter.py``).  That script

* reads the limit from the target's tokenizer -- its end-of-text token,
  whose id is the target's ``eos_token_id`` (248044);
* checks that the draft's own embedding and its output head are the
  target's table, so they may be shared or cut;
* cuts the head and the Markov projection to the rows from the limit up
  (32801 rows), and drops the draft's input embedding;
* writes ``d2t``, the table that maps a draft row to a token id.  vLLM
  reads it as an offset (``token = draft_id + d2t[draft_id]``) and the
  upstream writes a constant; this repository's DSpark loader maps a row to
  its token id, so the table written here holds ``limit + i``.

The engine reduces the *converted* package at load time.  A quantised row
does not depend on its neighbours, so cutting the quantised rows and
quantising the cut rows give the same bytes.

The dump has the layout the engine writes (``RMI_ACE_DRAFTER_DUMP``), so
the two files are compared byte for byte.
"""

import argparse
import json
from pathlib import Path
import struct
import sys

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.converter.utils.gguf import GGML_F32  # noqa: E402
from tools.converter.utils.quantize_gguf import quantize_tensor  # noqa: E402

MAGIC = b"ACEDRAFT1"


def load_tensor(archive, name):
    """One tensor of a safetensors archive, as a torch tensor."""
    from safetensors import safe_open

    with safe_open(str(archive), framework="pt", device="cpu") as handle:
        if name not in handle.keys():
            raise SystemExit(f"the checkpoint has no {name}")
        return handle.get_tensor(name)


def target_limit(checkpoint: Path) -> int:
    """The upstream's limit: the target's end-of-text token.

    ``acemusic/backend/pytorch/lm_reduce_drafter.py`` reads it with
    ``tokenizer.convert_tokens_to_ids("")`` -- the end-of-text token, whose
    id is the target's ``eos_token_id``.  The id is read from the config
    here; the tokenizer is checked to agree.
    """
    config = json.loads((checkpoint / "lm" / "config.json").read_text(encoding="utf-8"))
    limit = int(config["text_config"]["eos_token_id"])
    tokens = json.loads((checkpoint / "lm" / "tokenizer.json").read_text(encoding="utf-8"))
    special = [token["id"] for token in tokens["added_tokens"] if token.get("special")]
    if limit not in special:
        raise SystemExit(f"the tokenizer has no special token with the id {limit}")
    return limit


def payload(name, values, dims, quant):
    """The package's bytes for one matrix, in the package's own format.

    The converter streams a matrix whose precision matches the checkpoint's
    straight through, and quantises the rest from the float32 values.
    """
    import torch

    if quant == "bf16":
        return values.contiguous().view(torch.int16).numpy().tobytes()
    raw = values.float().contiguous().numpy().astype("<f4").tobytes()
    if quant == "f32":
        return raw
    _, out = quantize_tensor(name, raw, GGML_F32, tuple(dims), quant)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="the upstream's drafter reduction")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--quant", default="bf16", choices=("f32", "bf16", "q8_0"))
    parser.add_argument("--dump", type=Path, required=True)
    options = parser.parse_args()

    import torch

    checkpoint = options.checkpoint
    limit = target_limit(checkpoint)
    table = load_tensor(
        checkpoint / "lm" / "model.safetensors", "model.language_model.embed_tokens.weight"
    )
    vocabulary, hidden = table.shape
    if not 0 < limit < vocabulary:
        raise SystemExit(f"the text limit {limit} is outside the vocabulary {vocabulary}")

    draft = checkpoint / "drafter" / "model.safetensors"
    embedding = load_tensor(draft, "embed_tokens.weight")
    head = load_tensor(draft, "lm_head.weight")
    markov = load_tensor(draft, "markov_head.markov_w2.weight")
    # The upstream refuses a draft it cannot share or cut.
    if embedding.dtype != table.dtype or not torch.equal(embedding, table):
        raise SystemExit("embed_tokens.weight differs from the target's embedding")
    if head.dtype != table.dtype or not torch.equal(head, table):
        raise SystemExit("lm_head.weight differs from the target's embedding")
    if len(markov) != vocabulary:
        raise SystemExit(f"markov_w2.weight has {len(markov)} rows, expected {vocabulary}")
    del embedding

    rows = vocabulary - limit
    head_values = head[limit:].contiguous()
    markov_values = markov[limit:].contiguous()
    markov_rank = markov_values.shape[1]

    # The package stores the matrices the way the GGUF does: the input
    # dimension is the contiguous one, so the rows of the checkpoint's
    # (rows, columns) layout are the GGUF's rows as well and the payload
    # needs no transpose.
    head_payload = payload(
        "drafter.output.weight",
        head_values,
        (hidden, rows),
        options.quant,
    )
    markov_payload = payload(
        "drafter.markov_head.markov_w2.weight",
        markov_values,
        (markov_rank, rows),
        options.quant,
    )
    head_bytes = head_payload
    markov_bytes = markov_payload

    # The map: the token id of every draft row.
    d2t = b"".join(struct.pack("<q", limit + row) for row in range(rows))

    dump = bytearray(MAGIC)
    dump += struct.pack("<QQQQQ", vocabulary, limit, rows, len(head_bytes), len(markov_bytes))
    dump += head_bytes
    dump += markov_bytes
    dump += d2t
    options.dump.write_bytes(bytes(dump))
    print(
        json.dumps(
            {
                "text_limit": limit,
                "vocabulary": vocabulary,
                "draft_vocab_size": rows,
                "head_bytes": len(head_bytes),
                "markov_bytes": len(markov_bytes),
                "bytes": len(dump),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
