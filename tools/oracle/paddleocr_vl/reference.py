"""Greedy CPU/F32 reference using the Transformers release pinned by PaddleOCR."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

PROMPTS = {
    "ocr": "OCR:", "table": "Table Recognition:", "formula": "Formula Recognition:",
    "chart": "Chart Recognition:", "seal": "Seal Recognition:", "spotting": "Spotting:",
}


def load_native_weights(model, gguf_path):
    """Use the independent gguf-py codecs, then run the unchanged HF graph in F32."""
    import gguf

    reader = gguf.GGUFReader(gguf_path)
    by_name = {tensor.name: tensor for tensor in reader.tensors}
    with torch.no_grad():
        for name, param in model.named_parameters():
            # Transformers nests the original vision, text, and projector under `model`.
            original = name.removeprefix("model.")
            if original.startswith("language_model."):
                original = "model." + original.removeprefix("language_model.")
            if original.startswith("projector."):
                original = "mlp_AR." + original.removeprefix("projector.")
            tensor = by_name[original]
            values = gguf.dequantize(tensor.data, tensor.tensor_type)
            param.copy_(torch.from_numpy(np.array(values, dtype=np.float32, copy=True)).reshape(param.shape))


def run(model, processor, path, task, max_tokens, out, instruction=None, system=None):
    start = time.perf_counter()
    size = dict(processor.image_processor.size)
    content = []
    if path is not None:
        image = Image.open(path).convert("RGB")
        if task == "spotting":
            size["longest_edge"] = 2048 * 28 * 28
            if image.width < 1500 and image.height < 1500:
                image = image.resize((image.width * 2, image.height * 2), Image.Resampling.LANCZOS)
        content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": PROMPTS[task] if instruction is None else instruction})
    messages = []
    if system is not None:
        messages.append({"role": "system", "content": [{"type": "text", "text": system}]})
    messages.append({"role": "user", "content": content})
    batch = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
        processor_kwargs={"images_kwargs": {"size": size}},
    )
    # Save discrete metadata and per-step raw logits, including the EOS decision.
    out.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        output = model.generate(**batch, do_sample=False, use_cache=True, max_new_tokens=max_tokens,
                                return_dict_in_generate=True, output_logits=True)
        if "image_grid_thw" in batch:
            positions, _ = model.model.get_rope_index(
                batch.input_ids, batch.mm_token_type_ids, image_grid_thw=batch.image_grid_thw,
            )
        else:
            positions = torch.arange(batch.input_ids.shape[-1]).expand(3, 1, -1)
    elapsed = time.perf_counter() - start
    ids = output.sequences[0, batch.input_ids.shape[-1]:].tolist()
    text = processor.decode(ids[:-1] if ids[-1:] == [processor.tokenizer.eos_token_id] else ids,
                            skip_special_tokens=False, clean_up_tokenization_spaces=False)
    np.save(out / "logits.npy", torch.cat(output.logits).numpy())
    if "pixel_values" in batch:
        np.save(out / "pixels.npy", batch.pixel_values.numpy())
    result = {"seconds": elapsed, "grid": batch.image_grid_thw.tolist() if "image_grid_thw" in batch else [],
              "prompt_ids": batch.input_ids[0].tolist(), "positions": positions[:, 0].T.tolist(),
              "generated_ids": ids, "text": text}
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(out, repr(text), ids, f"{elapsed:.3f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--sample", action="extend", nargs="+")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--instruction-file", type=Path, help="override the task's prompt with UTF-8 text")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="eager", local_files_only=True,
    ).eval()
    if args.gguf:
        load_native_weights(model, args.gguf)
    instruction = args.instruction_file.read_text(encoding="utf-8") if args.instruction_file else None
    for sample in args.sample or ["ocr"]:
        run(model, processor, args.inputs / f"{sample}.png", "ocr" if sample == "resize" else sample,
            args.max_tokens, args.output / sample, instruction=instruction)


if __name__ == "__main__":
    main()
