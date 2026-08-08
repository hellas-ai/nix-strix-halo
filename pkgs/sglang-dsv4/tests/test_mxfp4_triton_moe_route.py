import ast
import unittest
from pathlib import Path

import sglang


sglang_root = Path(sglang.__file__).parent
helper_path = (
    sglang_root
    / "srt"
    / "layers"
    / "moe"
    / "moe_runner"
    / "triton_utils"
    / "mxfp4_moe_amd.py"
)
helper_source = helper_path.read_text()
helper_tree = ast.parse(helper_source, filename=str(helper_path))

fp8_path = sglang_root / "srt" / "layers" / "quantization" / "fp8.py"
fp8_source = fp8_path.read_text()

align_path = sglang_root / "jit_kernel" / "csrc" / "moe" / "moe_align_kernel.cu"
align_source = align_path.read_text()


class TestMxfp4TritonMoeRoute(unittest.TestCase):
    def test_helper_keeps_weights_packed_for_both_gemms(self):
        gemm_calls = [
            node
            for node in ast.walk(helper_tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_run_mxfp4_gemm"
        ]
        self.assertEqual(len(gemm_calls), 2)
        self.assertIn("weight.view(torch.uint8)", helper_source)
        self.assertIn("weight_mx_scale.view(torch.uint8)", helper_source)

    def test_second_stage_uses_flattened_routes_and_weights_once(self):
        self.assertIn("top_k=1", helper_source)
        self.assertIn("mul_routed_weight=not apply_router_weight_on_input", helper_source)
        self.assertIn("del routed_scaling_factor", helper_source)
        self.assertNotIn("combined.mul_", helper_source)

    def test_fp4_scales_are_e8m0_without_global_aiter_dispatch(self):
        self.assertIn(
            "fp4_scale_dtype = torch.float8_e8m0fnu",
            fp8_source,
        )
        canonical_pos = fp8_source.index("checkpoint-canonical packed")
        fnuz_pos = fp8_source.index(
            "# If ROCm, normalize the weights and scales to e4m3fnuz",
            canonical_pos,
        )
        self.assertLess(canonical_pos, fnuz_pos)

    def test_hip_moe_aligner_uses_the_platform_mask_width(self):
        self.assertIn("decltype(device::kFullMask)", align_source)
        self.assertIn("mask = device::kFullMask", align_source)


if __name__ == "__main__":
    unittest.main()
