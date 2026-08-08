import ast
import builtins
import collections
import concurrent.futures
import itertools
import logging
import os
import tempfile
import unittest
from pathlib import Path
from typing import Generator, List, Optional, Tuple
from unittest import mock

import safetensors
import safetensors.torch
import sglang
import torch
from tqdm.auto import tqdm


module_path = (
    Path(sglang.__file__).parent / "srt" / "model_loader" / "weight_utils.py"
)
module_tree = ast.parse(module_path.read_text(), filename=str(module_path))
function_names = {
    "_prefetch_checkpoint_file",
    "buffered_multi_thread_safetensors_weights_iterator",
}
function_nodes = [
    node
    for node in module_tree.body
    if isinstance(node, ast.FunctionDef) and node.name in function_names
]
assert {node.name for node in function_nodes} == function_names
function_module = ast.Module(body=function_nodes, type_ignores=[])


def get_bool_env_var(name, default="false"):
    return os.environ.get(name, default).lower() in {"1", "true"}


namespace = {
    "BAR_FORMAT": None,
    "Generator": Generator,
    "List": List,
    "Optional": Optional,
    "Tuple": Tuple,
    "collections": collections,
    "concurrent": concurrent,
    "get_bool_env_var": get_bool_env_var,
    "itertools": itertools,
    "logger": logging.getLogger(__name__),
    "safetensors": safetensors,
    "torch": torch,
    "tqdm": tqdm,
}
exec(compile(function_module, str(module_path), "exec"), namespace)
prefetch_checkpoint_file = namespace["_prefetch_checkpoint_file"]
buffered_iterator = namespace[
    "buffered_multi_thread_safetensors_weights_iterator"
]


class TestDsv4BoundedShardPrefetch(unittest.TestCase):
    env_name = "SGLANG_DSV4_BOUNDED_SHARD_PREFETCH"

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.shards = []
        for index in range(2):
            path = Path(self.temp_dir.name) / f"model-{index}.safetensors"
            safetensors.torch.save_file(
                {f"weight_{index}": torch.arange(4, dtype=torch.float32)},
                path,
            )
            self.shards.append(str(path))

    def consume(self, **kwargs):
        return list(
            buffered_iterator(
                self.shards,
                max_workers=1,
                **kwargs,
            )
        )

    def test_disabled_preserves_generic_prefetch(self):
        all_files = mock.Mock()
        one_file = mock.Mock()
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.dict(
                namespace,
                {
                    "_prefetch_all_checkpoints": all_files,
                    "_prefetch_checkpoint_file": one_file,
                },
            ),
        ):
            loaded = self.consume(prefetch=True, prefetch_num_threads=3)

        self.assertEqual([name for name, _ in loaded], ["weight_0", "weight_1"])
        all_files.assert_called_once_with(sorted(self.shards), num_threads=3)
        one_file.assert_not_called()

    def test_enabled_warms_each_shard_immediately_before_safe_open(self):
        events = []
        real_safe_open = safetensors.safe_open

        def record_prefetch(path, *, block_size):
            events.append(("prefetch", path, block_size))

        def record_safe_open(path, *args, **kwargs):
            events.append(("safe_open", path))
            return real_safe_open(path, *args, **kwargs)

        all_files = mock.Mock()
        with (
            mock.patch.dict(os.environ, {self.env_name: "1"}, clear=True),
            mock.patch.dict(
                namespace,
                {
                    "_prefetch_checkpoint_file": mock.Mock(
                        side_effect=record_prefetch
                    ),
                    "_prefetch_all_checkpoints": all_files,
                },
            ),
            mock.patch.object(
                safetensors,
                "safe_open",
                side_effect=record_safe_open,
            ),
            mock.patch.object(
                safetensors.torch,
                "load",
                side_effect=AssertionError("whole-file load must not run"),
            ),
        ):
            loaded = self.consume(prefetch=True)

        self.assertEqual([name for name, _ in loaded], ["weight_0", "weight_1"])
        self.assertEqual(
            events,
            [
                ("prefetch", self.shards[0], 16 * 1024 * 1024),
                ("safe_open", self.shards[0]),
                ("prefetch", self.shards[1], 16 * 1024 * 1024),
                ("safe_open", self.shards[1]),
            ],
        )
        all_files.assert_not_called()

    def test_enabled_without_generic_prefetch_flag(self):
        one_file = mock.Mock()
        with (
            mock.patch.dict(os.environ, {self.env_name: "true"}, clear=True),
            mock.patch.dict(namespace, {"_prefetch_checkpoint_file": one_file}),
        ):
            self.consume(prefetch=False)

        self.assertEqual(
            [
                (call.args[0], call.kwargs["block_size"])
                for call in one_file.call_args_list
            ],
            [(shard, 16 * 1024 * 1024) for shard in self.shards],
        )

    def test_enabled_rejects_non_mmap_loader(self):
        with mock.patch.dict(os.environ, {self.env_name: "1"}, clear=True):
            with self.assertRaisesRegex(ValueError, "requires mmap-safe"):
                self.consume(disable_mmap=True)

    def test_prefetch_reader_uses_only_fixed_size_chunks(self):
        block_size = 16 * 1024 * 1024

        class RecordingReader:
            def __init__(self):
                self.read_sizes = []
                self.remaining = 2

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, size):
                self.read_sizes.append(size)
                if self.remaining:
                    self.remaining -= 1
                    return b"x"
                return b""

        reader = RecordingReader()
        with mock.patch.object(builtins, "open", return_value=reader):
            prefetch_checkpoint_file(
                "unused.safetensors", block_size=block_size
            )

        self.assertEqual(reader.read_sizes, [block_size, block_size, block_size])


if __name__ == "__main__":
    unittest.main()
