import ast
import functools
import json
import logging
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional
from unittest import mock

import sglang


module_path = (
    Path(sglang.__file__).parent
    / "srt"
    / "layers"
    / "quantization"
    / "fp8_kernel.py"
)
module_tree = ast.parse(module_path.read_text(), filename=str(module_path))
function_node = next(
    node
    for node in module_tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "get_w8a8_block_fp8_configs"
)
function_module = ast.Module(body=[function_node], type_ignores=[])
namespace = {
    "__file__": str(module_path),
    "__name__": "sglang_w8a8_config_lookup_under_test",
    "Any": Any,
    "Dict": Dict,
    "Optional": Optional,
    "functools": functools,
    "get_device_name": lambda: "AMD Radeon 8060S Graphics",
    "json": json,
    "logger": logging.getLogger(__name__),
    "log_info_on_rank0": lambda *args, **kwargs: None,
    "os": os,
    "torch": SimpleNamespace(
        _dynamo=SimpleNamespace(is_compiling=lambda: False),
    ),
    "_is_cuda": False,
    "_is_hip": True,
}
exec(compile(function_module, str(module_path), "exec"), namespace)
get_w8a8_block_fp8_configs = namespace["get_w8a8_block_fp8_configs"]


class TestW8A8RadeonConfigFallback(unittest.TestCase):
    device_name = "AMD Radeon 8060S Graphics"
    exact_name = (
        "N=1536,K=4096,device_name=AMD_Radeon_8060S_Graphics,"
        "dtype=fp8_w8a8,block_shape=[128, 128].json"
    )
    generic_name = (
        "N=1536,K=4096,device_name=AMD_Radeon_Graphics,"
        "dtype=fp8_w8a8,block_shape=[128, 128].json"
    )
    raw_config = {
        "1": {
            "BLOCK_SIZE_M": 32,
            "BLOCK_SIZE_N": 16,
            "BLOCK_SIZE_K": 128,
            "GROUP_SIZE_M": 8,
            "num_warps": 4,
            "num_stages": 2,
            "waves_per_eu": 0,
        }
    }

    def setUp(self):
        get_w8a8_block_fp8_configs.cache_clear()

    def tearDown(self):
        get_w8a8_block_fp8_configs.cache_clear()

    def lookup(
        self,
        *,
        is_hip,
        existing_names,
        n=1536,
        k=4096,
        block_n=128,
        block_k=128,
    ):
        opened = mock.mock_open(read_data=json.dumps(self.raw_config))

        def exists(path):
            return os.path.basename(path) in existing_names

        namespace["_is_hip"] = is_hip
        namespace["get_device_name"] = lambda: self.device_name
        with (
            mock.patch.object(os.path, "exists", side_effect=exists),
            mock.patch("builtins.open", opened),
        ):
            configs = get_w8a8_block_fp8_configs(n, k, block_n, block_k)
        return configs, opened

    def test_strix_halo_uses_generic_radeon_table_when_exact_is_missing(self):
        configs, opened = self.lookup(is_hip=True, existing_names={self.generic_name})

        self.assertEqual(configs, {1: self.raw_config["1"]})
        self.assertEqual(os.path.basename(opened.call_args.args[0]), self.generic_name)

    def test_exact_product_table_wins(self):
        configs, opened = self.lookup(
            is_hip=True,
            existing_names={self.exact_name, self.generic_name},
        )

        self.assertEqual(configs, {1: self.raw_config["1"]})
        self.assertEqual(os.path.basename(opened.call_args.args[0]), self.exact_name)

    def test_non_hip_does_not_borrow_radeon_table(self):
        configs, opened = self.lookup(is_hip=False, existing_names={self.generic_name})

        self.assertIsNone(configs)
        opened.assert_not_called()

    def test_missing_generic_table_uses_conservative_strix_fallback(self):
        configs, opened = self.lookup(is_hip=True, existing_names=set())

        self.assertEqual(
            configs,
            {
                1: {
                    "BLOCK_SIZE_M": 32,
                    "BLOCK_SIZE_N": 16,
                    "BLOCK_SIZE_K": 128,
                    "GROUP_SIZE_M": 8,
                    "num_warps": 4,
                    "num_stages": 2,
                    "waves_per_eu": 0,
                }
            },
        )
        opened.assert_not_called()

    def test_conservative_fallback_rejects_unvalidated_block_shape(self):
        configs, opened = self.lookup(
            is_hip=True,
            existing_names=set(),
            n=2048,
            k=4096,
            block_n=64,
            block_k=128,
        )

        self.assertIsNone(configs)
        opened.assert_not_called()


if __name__ == "__main__":
    unittest.main()
