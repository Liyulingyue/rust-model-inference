import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import gguf
import torch

from tools.converter.utils.gguf import GGML_BF16, GGML_F32, GGML_Q8_0, GgufWriter


class GgufReferenceTest(unittest.TestCase):
    def test_preserved_bf16_tables_and_packed_projection_load_together(self):
        # The official implementation is a wheel the validation host installs
        # (`kandinsky_image_sr`); it is neither on PyPI nor in this
        # repository, so the test skips when it is absent. Only this one
        # import is checked for presence: anything else that fails to import
        # is a real error and has to keep failing loudly.
        if importlib.util.find_spec("kandinsky_image_sr") is None:
            self.skipTest("the reference wheel `kandinsky_image_sr` is not installed")
        from diffusers.quantizers.gguf.utils import GGUFParameter
        from kandinsky_image_sr import KandinskyImageSRBakedTransformer3DModel, KandinskyImageSRPipeline
        from kandinsky_image_sr.quantization import gguf_config

        from reference import load_quantized_pipeline

        model = KandinskyImageSRBakedTransformer3DModel(
            in_visual_dim=2, out_visual_dim=2, model_dim=32, ff_dim=32,
            time_dim=8, num_visual_blocks=1, axes_dims=(8, 8, 16),
            baked_latent_size=2, baked_visual_modulation=True,
        )
        table = "visual_transformer_blocks.0.visual_modulation_table"
        bias = "visual_embeddings.in_layer.bias"
        bf16_matrix = "visual_embeddings.in_layer.weight"
        packed_matrix = "visual_transformer_blocks.0.self_attention.to_query.weight"
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory)
            model.save_config(bundle / "transformer")
            config = model.load_config(bundle, subfolder="transformer")
            gguf_file = bundle / "synthetic.gguf"
            writer = GgufWriter(gguf_file)
            writer.add_meta("general.architecture", "kandinsky-imagesr")
            writer.add_meta("kandinsky-imagesr.transformer_config", gguf_config(config))
            tensors = model.state_dict()
            native = {}
            for name, tensor in tensors.items():
                if name in (table, bias, bf16_matrix):
                    value = torch.linspace(-1, 1, tensor.numel()).reshape(tensor.shape)
                    native[name] = value.to(torch.bfloat16)
                    kind, raw = GGML_BF16, native[name].view(torch.int16).numpy().tobytes()
                elif name == packed_matrix:
                    packed = gguf.quantize(tensor.numpy(), gguf.GGMLQuantizationType.Q8_0)
                    kind, raw = GGML_Q8_0, packed.tobytes()
                else:
                    kind, raw = GGML_F32, tensor.float().numpy().tobytes()
                writer.add_tensor(name, kind, tuple(reversed(tensor.shape)), raw)
            writer.write()
            with patch.object(
                KandinskyImageSRPipeline, "from_pretrained", return_value=SimpleNamespace(vae=Mock()),
            ) as create_pipeline:
                load_quantized_pipeline(str(bundle), gguf_file, "cpu")

            actual = create_pipeline.call_args.kwargs["transformer"].state_dict()
            for name, expected in native.items():
                self.assertEqual(actual[name].dtype, torch.bfloat16)
                self.assertNotIsInstance(actual[name], GGUFParameter)
                torch.testing.assert_close(actual[name], expected, atol=0, rtol=0)
            self.assertEqual(actual["time_embed_table"].dtype, torch.float32)
            self.assertIsInstance(actual[packed_matrix], GGUFParameter)
            self.assertEqual(actual[packed_matrix].quant_type, gguf.GGMLQuantizationType.Q8_0)
            self.assertEqual(actual[packed_matrix].as_tensor().numpy().tobytes(), packed.tobytes())
