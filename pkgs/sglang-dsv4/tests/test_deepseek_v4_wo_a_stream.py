import unittest

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip(
        "SGLang DeepSeek-V4 module import requires a GPU runtime",
        allow_module_level=True,
    )

from sglang.srt.models.deepseek_v4 import _dequant_fp8, _dequant_fp8_wo_a


class TestDeepseekV4WoAStream(unittest.TestCase):
    weight_name = "model.layers.1.self_attn.wo_a.weight"
    scale_name = "model.layers.1.self_attn.wo_a.scale"

    def setUp(self):
        self.weight = torch.linspace(-1, 1, 128 * 128).reshape(128, 128).to(
            torch.float8_e4m3fn
        )
        self.scale = torch.tensor([[1.5]], dtype=torch.float32)
        self.expected = _dequant_fp8(self.weight, self.scale)

    def assert_dequantized(self, items):
        outputs = dict(_dequant_fp8_wo_a(items))
        self.assertEqual(set(outputs), {"unrelated", self.weight_name})
        self.assertTrue(torch.equal(outputs[self.weight_name], self.expected))

    def test_scale_then_weight(self):
        self.assert_dequantized(
            [
                (self.scale_name, self.scale),
                ("unrelated", torch.tensor(7)),
                (self.weight_name, self.weight),
            ]
        )

    def test_weight_then_scale(self):
        self.assert_dequantized(
            [
                (self.weight_name, self.weight),
                ("unrelated", torch.tensor(7)),
                (self.scale_name, self.scale),
            ]
        )

    def test_yields_a_pair_without_materializing_the_rest(self):
        visited = []

        def source():
            visited.append(self.scale_name)
            yield self.scale_name, self.scale
            visited.append(self.weight_name)
            yield self.weight_name, self.weight
            visited.append("tail")
            yield "tail", torch.tensor(9)

        name, output = next(iter(_dequant_fp8_wo_a(source())))
        self.assertEqual(name, self.weight_name)
        self.assertTrue(torch.equal(output, self.expected))
        self.assertEqual(visited, [self.scale_name, self.weight_name])

    def test_preserves_fp8_checkpoint_without_any_scales(self):
        outputs = dict(_dequant_fp8_wo_a([(self.weight_name, self.weight)]))
        self.assertIs(outputs[self.weight_name], self.weight)

    def test_rejects_a_missing_scale_in_a_scaled_checkpoint(self):
        missing_name = "model.layers.2.self_attn.wo_a.weight"
        items = [
            (self.scale_name, self.scale),
            (self.weight_name, self.weight),
            (missing_name, self.weight),
        ]
        with self.assertRaisesRegex(ValueError, "Missing fp8 wo_a scale"):
            list(_dequant_fp8_wo_a(items))


if __name__ == "__main__":
    unittest.main()
