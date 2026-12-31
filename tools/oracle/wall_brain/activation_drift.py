"""Localize accumulated activation-rounding error on the text prefill."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .compare import logits, metrics, traces, values
from .reference import from_gguf


def relative(x, y):
    return metrics(x.reshape(1, -1), y.reshape(1, -1))["max_rl2"]


@torch.inference_mode()
def diagnose(args):
    torch.set_num_threads(8)
    torch.manual_seed(0)
    batch = json.loads((args.reference / "inputs.json").read_text())["text"]
    rows = traces(args.trace)
    if values(rows, "prompt_ids", "token_ids") != batch["input_ids"]:
        raise ValueError("layer trace does not match the reference prompt")
    cpu = logits(traces(args.cpu / "cli-chat-text.jsonl"))[:1]
    source = np.load(args.reference / "text.npy")[:1]
    tensors = {k: torch.tensor(v) for k, v in batch.items()}
    recorded = []
    for i in range(32):
        paths = (r["binary_path"] for r in rows if r["name"] == f"l_out-{i}")
        x = np.stack([np.fromfile(p, dtype="<f4") for p in paths])
        if x.shape != (len(batch["input_ids"][0]), 4096):
            raise ValueError(f"invalid hidden states at layer {i}")
        recorded.append(x)

    report = {"traced_vs_batched": relative(logits(rows), cpu)}

    def first_step(model):
        result = model.generate(
            **tensors,
            do_sample=False,
            use_cache=True,
            max_new_tokens=1,
            output_logits=True,
            return_dict_in_generate=True,
        )
        return result.logits[0].float().numpy()

    def probe_layers(model, reset):
        errors = []

        def compare_layer(module, inputs, output):
            expected = recorded[len(errors)]
            errors.append(relative(expected, output[0].numpy()))
            if reset:
                # Compare before replacing the next block's input.
                return torch.from_numpy(expected)[None]

        handles = [
            layer.register_forward_hook(compare_layer)
            for layer in model.model.language_model.layers
        ]
        result = first_step(model)
        for handle in handles:
            handle.remove()
        if len(errors) != len(recorded):
            raise ValueError("incomplete decoder trace")
        if not reset:
            report["reference_replay"] = relative(result, source)
        return {"layer_rl2": errors, "logits_rl2": relative(cpu, result)}

    def control_run(model, baseline):
        # Independent Transformers-only control. No Rust tensor enters this run.
        control = {}

        def perturb(module, inputs, output):
            changed = torch.nextafter(output, torch.full_like(output, torch.inf))
            control["embedding_rl2"] = relative(changed.numpy(), output.numpy())
            return changed

        handle = model.get_input_embeddings().register_forward_hook(perturb)
        changed = first_step(model)
        handle.remove()
        control["logits"] = metrics(changed, baseline)
        control["top1"] = [int(x.argmax()) for x in (baseline, changed)]
        return control

    # Q8_0 and K projections now keep F32 inputs. QDQ is the counterfactual.
    model = from_gguf(args.model, args.gguf, activation_qdq=False, stream_weights=True)
    report["accumulated"] = probe_layers(model, False)
    report["same_input"] = probe_layers(model, True)
    report["one_ulp_float"] = control_run(model, source)
    del model
    model = from_gguf(args.model, args.gguf, activation_qdq=True, stream_weights=True)
    report["one_ulp_qdq"] = control_run(model, first_step(model))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gguf", type=Path, nargs=2, required=True)
    args = parser.parse_args()
    data = diagnose(args)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
