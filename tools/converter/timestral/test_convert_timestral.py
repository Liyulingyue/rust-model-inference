import json
import unittest
from tools.converter.timestral.convert_timestral import (
    CONFIG,
    _IMPLEMENTED,
    tensor_contracts,
    validate_config,
)


class ContractTest(unittest.TestCase):
    def test_exact_209m_contract(self):
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        shapes = tensor_contracts(config)
        self.assertEqual(sum(__import__('math').prod(s) for s in shapes.values()), 209312256)
        self.assertEqual(shapes['transformer.layers.3.attns.1.wQKV.weight'], (2304, 768))
        self.assertNotIn('transformer.layers.2.attns.1.wQKV.weight', shapes)
        self.assertEqual(shapes['head.projection.output_layer.weight'], (672, 3072))
        for key, value in [('d_model', 1024), ('rope_partial_factor', 1.), ('use_asinh', False),
                           ('split_context_horizon_attn', False), ('extra', True)]:
            with self.assertRaisesRegex(ValueError, 'configuration'):
                validate_config(dict(config, **{key: value}))

    def test_the_pinned_copy_agrees_with_the_converters_pins(self):
        """The repo's config copy and the converter's pins must not drift.

        The two directions are covered by the two tests: the first one
        rejects a config the pins disagree with, this one rejects a pinned
        copy that the pins disagree with.
        """
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        for key, value in _IMPLEMENTED.items():
            self.assertEqual(config.get(key), value, f'config field {key} drifted')


if __name__ == '__main__':
    unittest.main()
