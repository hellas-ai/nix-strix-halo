import ast
import os
import unittest
from pathlib import Path
from unittest import mock

import sglang


module_path = (
    Path(sglang.__file__).parent
    / "srt"
    / "layers"
    / "attention"
    / "nsa"
    / "triton_decode"
    / "triton_mla_kernels_decode_fused.py"
)
module_tree = ast.parse(module_path.read_text(), filename=str(module_path))
helper_node = next(
    node
    for node in module_tree.body
    if isinstance(node, ast.FunctionDef) and node.name == "_dsv4_autotune_configs"
)
namespace = {"os": os}
exec(
    compile(ast.Module(body=[helper_node], type_ignores=[]), str(module_path), "exec"),
    namespace,
)
bound_configs = namespace["_dsv4_autotune_configs"]


class TestDsv4FusedAttentionAutotuneCap(unittest.TestCase):
    env_name = "SGLANG_DSV4_FUSED_ATTN_AUTOTUNE_MAX_CONFIGS"

    def test_unset_preserves_all_upstream_configs(self):
        configs = [object(), object(), object()]
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIs(bound_configs(configs), configs)

    def test_positive_limit_keeps_small_first_prefix(self):
        configs = ["small", "medium", "large"]
        with mock.patch.dict(os.environ, {self.env_name: "2"}, clear=True):
            self.assertEqual(bound_configs(configs), ["small", "medium"])

    def test_invalid_limits_fail_loudly(self):
        for value in ("0", "-1", "many"):
            with self.subTest(value=value):
                with mock.patch.dict(
                    os.environ, {self.env_name: value}, clear=True
                ):
                    with self.assertRaisesRegex(ValueError, self.env_name):
                        bound_configs(["small"])

    def test_every_fused_attention_autotuner_is_bounded(self):
        bounded_lists = []
        for node in module_tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for decorator in node.decorator_list:
                if not (
                    isinstance(decorator, ast.Call)
                    and isinstance(decorator.func, ast.Attribute)
                    and decorator.func.attr == "autotune"
                ):
                    continue
                configs_kw = next(
                    keyword for keyword in decorator.keywords if keyword.arg == "configs"
                )
                self.assertIsInstance(configs_kw.value, ast.Call)
                self.assertIsInstance(configs_kw.value.func, ast.Name)
                self.assertEqual(
                    configs_kw.value.func.id, "_dsv4_autotune_configs"
                )
                config_list = configs_kw.value.args[0]
                self.assertIsInstance(config_list, ast.List)
                bounded_lists.append(config_list)

                first_config = config_list.elts[0]
                shape = {
                    key.value: value.value
                    for key, value in zip(
                        first_config.args[0].keys, first_config.args[0].values
                    )
                }
                self.assertEqual(shape["BLOCK_H"], 16)
                self.assertLessEqual(shape.get("BLOCK_N", 0), 64)

        self.assertEqual(len(bounded_lists), 5)


if __name__ == "__main__":
    unittest.main()
