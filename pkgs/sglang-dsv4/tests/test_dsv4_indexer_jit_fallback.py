import ast
import unittest
from pathlib import Path

import sglang


sglang_root = Path(sglang.__file__).parent
elementwise_path = sglang_root / "jit_kernel" / "dsv4" / "elementwise.py"
elementwise_source = elementwise_path.read_text()
elementwise_tree = ast.parse(elementwise_source, filename=str(elementwise_path))

kernel_path = (
    sglang_root
    / "jit_kernel"
    / "csrc"
    / "deepseek_v4"
    / "main_norm_rope.cuh"
)
kernel_source = kernel_path.read_text()

fp8_utils_path = (
    sglang_root
    / "jit_kernel"
    / "include"
    / "sgl_kernel"
    / "deepseek_v4"
    / "fp8_utils.cuh"
)
fp8_utils_source = fp8_utils_path.read_text()


class TestDsv4IndexerJitFallback(unittest.TestCase):
    def test_missing_packaged_hip_op_falls_back_to_jit(self):
        function = next(
            node
            for node in elementwise_tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "fused_q_indexer_rope_hadamard_quant"
        )
        source = ast.get_source_segment(elementwise_source, function)
        self.assertIsNotNone(source)
        self.assertIn("getattr(torch.ops.sgl_kernel", source)
        self.assertIn("if hip_op is not None", source)
        self.assertIn("_jit_main_q_indexer_rope_hadamard_quant_module", source)
        self.assertIn("q_fp8.view(torch.uint8) if _is_hip else q_fp8", source)

    def test_hadamard_shuffles_use_platform_mask_width(self):
        self.assertEqual(kernel_source.count("__shfl_xor_sync(device::kFullMask"), 2)
        self.assertNotIn("__shfl_xor_sync(0xFFFFFFFFu", kernel_source)

    def test_e4m3fn_keeps_the_legal_top_exponent_bin(self):
        self.assertIn("if (exp8 > kMaxExp)", fp8_utils_source)
        self.assertIn("if (exp8 == kMaxExp && mant3 == 7)", fp8_utils_source)
        self.assertNotIn("if (exp8 >= kMaxExp)", fp8_utils_source)
        self.assertIn("remainder == kHalfway && (mant3 & 1)", fp8_utils_source)
        self.assertIn("kMinSubnormExp - 1", fp8_utils_source)


if __name__ == "__main__":
    unittest.main()
