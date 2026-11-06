import ast
import unittest
from pathlib import Path

import sglang


sglang_root = Path(sglang.__file__).parent
indexer_source = (
    sglang_root / "srt" / "layers" / "attention" / "dsv4" / "indexer.py"
).read_text()
server_args_source = (sglang_root / "srt" / "server_args.py").read_text()


class TestDsv4Gfx11IndexerRoute(unittest.TestCase):
    def test_fp8_cache_interpretation_uses_arch_specific_dtype(self):
        self.assertIn(
            "from sglang.srt.layers.quantization.fp8_kernel import is_fp8_fnuz",
            indexer_source,
        )
        self.assertIn(
            "FP8_DTYPE = torch.float8_e4m3fnuz if is_fp8_fnuz() else torch.float8_e4m3fn",
            indexer_source,
        )

    def test_gfx11_disables_the_cdna_aiter_indexer(self):
        tree = ast.parse(server_args_source)
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "startswith"
        ]
        self.assertTrue(
            any(
                call.args
                and isinstance(call.args[0], ast.Constant)
                and call.args[0].value == "gfx11"
                for call in calls
            )
        )
        self.assertIn(
            'use_gfx11_torch_indexer = gcn_arch.startswith("gfx11")',
            server_args_source,
        )
        self.assertIn("not use_gfx11_torch_indexer", server_args_source)
        self.assertIn(
            "SGLANG_TOPK_TRANSFORM_512_TORCH.set(use_gfx11_torch_indexer)",
            server_args_source,
        )


if __name__ == "__main__":
    unittest.main()
