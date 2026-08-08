import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional
from unittest import mock

import sglang


module_path = (
    Path(sglang.__file__).parent
    / "srt"
    / "layers"
    / "quantization"
    / "fp8_utils.py"
)
module_tree = ast.parse(module_path.read_text(), filename=str(module_path))
function_node = next(
    node
    for node in module_tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "triton_w8a8_block_fp8_linear"
)
function_module = ast.Module(body=[function_node], type_ignores=[])

model_path = Path(sglang.__file__).parent / "srt" / "models" / "deepseek_v2.py"
model_tree = ast.parse(model_path.read_text(), filename=str(model_path))


class StubTensor:
    def __init__(self, shape, dtype):
        self.shape = shape
        self.dtype = dtype
        self.view_calls = []
        self.to_calls = []
        self.added_bias = None

    def view(self, *shape):
        self.view_calls.append(shape)
        return self

    def to(self, *, dtype):
        self.to_calls.append(dtype)
        self.dtype = dtype
        return self

    def __iadd__(self, bias):
        self.added_bias = bias
        return self


class TestW8A8PrequantizedInput(unittest.TestCase):
    def test_fused_activation_requests_sglang_fp8_dtype(self):
        imports_fp8_dtype = any(
            isinstance(node, ast.ImportFrom)
            and node.module == "sglang.srt.layers.quantization.fp8_kernel"
            and any(alias.name == "fp8_dtype" for alias in node.names)
            for node in ast.walk(model_tree)
        )
        dtype_arguments = [
            keyword.value
            for node in ast.walk(model_tree)
            if isinstance(node, ast.Call)
            and (
                (isinstance(node.func, ast.Name) and node.func.id == "fused_clamp_act_mul")
                or (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "fused_clamp_act_mul"
                )
            )
            for keyword in node.keywords
            if keyword.arg == "dtype_quant"
        ]

        self.assertTrue(imports_fp8_dtype)
        self.assertTrue(
            any(
                isinstance(value, ast.Name) and value.id == "fp8_dtype"
                for value in dtype_arguments
            )
        )

    def build_function(self, *, bpreshuffle=False):
        quantize = mock.Mock()
        matmul = mock.Mock(return_value=StubTensor((2, 1536), "kernel-output"))
        as_strided = mock.Mock(side_effect=lambda tensor, shape, stride: tensor)
        namespace = {
            "List": List,
            "Optional": Optional,
            "_use_aiter_bpreshuffle_gfx95": bpreshuffle,
            "fp8_dtype": "fp8",
            "per_token_group_quant_fp8": quantize,
            "torch": SimpleNamespace(
                Tensor=StubTensor,
                as_strided=as_strided,
                bfloat16="bf16",
            ),
            "w8a8_block_fp8_matmul_triton": matmul,
        }
        exec(compile(function_module, str(module_path), "exec"), namespace)
        return (
            namespace["triton_w8a8_block_fp8_linear"],
            quantize,
            matmul,
            as_strided,
        )

    def test_prequantized_input_is_not_requantized_and_returns_bf16(self):
        linear, quantize, matmul, as_strided = self.build_function()
        activation = StubTensor((2, 4096), "fp8")
        scale = StubTensor((2, 32), "fp32")
        weight = StubTensor((1536, 4096), "fp8")
        weight_scale = StubTensor((12, 32), "fp32")
        bias = object()

        result = linear(
            activation,
            weight,
            [128, 128],
            weight_scale,
            input_scale=scale,
            bias=bias,
        )

        quantize.assert_not_called()
        as_strided.assert_not_called()
        args = matmul.call_args.args
        self.assertIs(args[0], activation)
        self.assertIs(args[2], scale)
        self.assertEqual(matmul.call_args.kwargs["output_dtype"], "bf16")
        self.assertEqual(result.dtype, "bf16")
        self.assertIs(result.added_bias, bias)
        self.assertIn((2, 1536), result.view_calls)

    def test_prequantized_uint8_input_is_rejected(self):
        linear, quantize, matmul, as_strided = self.build_function()
        activation = StubTensor((2, 4096), "uint8")
        scale = StubTensor((2, 32), "fp32")
        weight = StubTensor((1536, 4096), "fp8")
        weight_scale = StubTensor((12, 32), "fp32")

        with self.assertRaisesRegex(AssertionError, "must have dtype fp8"):
            linear(
                activation,
                weight,
                [128, 128],
                weight_scale,
                input_scale=scale,
            )

        quantize.assert_not_called()
        matmul.assert_not_called()
        as_strided.assert_not_called()

    def test_dynamic_input_keeps_existing_quantization_and_output_dtype(self):
        linear, quantize, matmul, as_strided = self.build_function()
        activation = StubTensor((2, 4096), "fp16")
        q_activation = StubTensor((2, 4096), "fp8")
        scale = StubTensor((2, 32), "fp32")
        quantize.return_value = (q_activation, scale)
        weight = StubTensor((1536, 4096), "fp8")
        weight_scale = StubTensor((12, 32), "fp32")

        result = linear(activation, weight, [128, 128], weight_scale)

        quantize.assert_called_once_with(
            activation, 128, column_major_scales=False
        )
        as_strided.assert_not_called()
        args = matmul.call_args.args
        self.assertIs(args[0], q_activation)
        self.assertIs(args[2], scale)
        self.assertEqual(matmul.call_args.kwargs["output_dtype"], "fp16")
        self.assertEqual(result.dtype, "fp16")

    def test_bpreshuffled_scale_gets_row_major_view(self):
        linear, quantize, matmul, as_strided = self.build_function(
            bpreshuffle=True
        )
        activation = StubTensor((2, 4096), "fp8")
        scale = StubTensor((2, 32), "fp32")
        weight = StubTensor((1536, 4096), "fp8")
        weight_scale = StubTensor((12, 32), "fp32")

        linear(
            activation,
            weight,
            [128, 128],
            weight_scale,
            input_scale=scale,
        )

        quantize.assert_not_called()
        as_strided.assert_called_once_with(scale, scale.shape, (1, scale.shape[0]))
        self.assertIs(matmul.call_args.args[2], scale)


if __name__ == "__main__":
    unittest.main()
