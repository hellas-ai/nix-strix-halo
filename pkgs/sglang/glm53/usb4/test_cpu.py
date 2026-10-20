"""Offline routing/preflight tests; no torch import or GPU initialization."""

import json
import ast
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from group_env import group_env, nccl_env_for_group
from preflight import HOSTS, PEERS, PP_HCA, TP_HCA, check, group_config

INSTALLED = Path(sys.argv.pop()) if len(sys.argv) == 2 else None


class Routing(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {
            "SGLANG_NCCL_ENV_BY_GROUP": json.dumps(group_config()),
            "NCCL_NET": "Socket",
        }, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_all_groups_follow_physical_cables(self):
        for name, entries in group_config().items():
            for entry in entries:
                left, right = (HOSTS[r] for r in entry["ranks"])
                port = 0 if name == "pp" else 1
                self.assertEqual(PEERS[left][port], right)
                self.assertEqual(PEERS[right][port], left)
                with nccl_env_for_group(name, entry["ranks"]) as enabled:
                    self.assertTrue(enabled)
                    self.assertEqual(os.environ["NCCL_NET"], "IB")
                    self.assertEqual(os.environ["RCCL_COMM_IB_HCA"], PP_HCA if port == 0 else TP_HCA)
                self.assertEqual(os.environ["NCCL_NET"], "Socket")
                self.assertNotIn("RCCL_COMM_IB_HCA", os.environ)

    def test_restores_on_failure_and_nested_context(self):
        with nccl_env_for_group("tp", [0, 1]):
            with self.assertRaises(RuntimeError):
                with nccl_env_for_group("pp", [0, 2]):
                    raise RuntimeError("communicator failed")
            self.assertEqual(os.environ["RCCL_COMM_IB_HCA"], TP_HCA)
        self.assertEqual(os.environ["NCCL_NET"], "Socket")

    def test_world_and_singletons_use_lan(self):
        self.assertEqual(group_env("world", [0, 1, 2, 3]), {})
        self.assertEqual(group_env("moe_tp", [0]), {})

    def test_uncabled_or_unknown_group_fails_closed(self):
        for name, ranks in (("pp", [0, 3]), ("tp", [0, 2]), ("new_group", [0, 1])):
            with self.assertRaises(ValueError):
                group_env(name, ranks)

    def test_invalid_override_rejected(self):
        config = group_config()
        config["tp"][0]["env"]["LD_PRELOAD"] = "bad"
        os.environ["SGLANG_NCCL_ENV_BY_GROUP"] = json.dumps(config)
        with self.assertRaises(ValueError):
            group_env("tp", [0, 1])

    def test_no_usb4_config_preserves_existing_runtime(self):
        del os.environ["SGLANG_NCCL_ENV_BY_GROUP"]
        with nccl_env_for_group("tp", [0, 1, 2, 3]) as enabled:
            self.assertFalse(enabled)
            self.assertEqual(os.environ["NCCL_NET"], "Socket")

    @unittest.skipIf(INSTALLED is None, "installed runtime not supplied")
    def test_installed_torch_and_pynccl_initialize_inside_group_context(self):
        source = INSTALLED / "sglang/srt/distributed/parallel_state.py"
        tree = ast.parse(source.read_text())
        contexts = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.With) and any(
                isinstance(item.context_expr, ast.Call)
                and isinstance(item.context_expr.func, ast.Name)
                and item.context_expr.func.id == "nccl_env_for_group"
                for item in node.items
            )
        ]
        self.assertEqual(len(contexts), 2)
        calls = []

        def create(*args, **kwargs):
            calls.append((dict(kwargs), dict(os.environ)))
            return object()

        scope = {
            "nccl_env_for_group": nccl_env_for_group,
            "torch": SimpleNamespace(distributed=SimpleNamespace(new_group=create)),
            "PyNcclCommunicator": create,
            "group_name": "pp", "ranks": [0, 2],
            "torch_distributed_backend": "nccl", "pg_options": None,
            "subgroup_timeout": None, "use_local_synchronization": False,
            "self": SimpleNamespace(
                device="cuda:0", ranks=[0, 2], cpu_group=object(),
                is_symmetric_memory_enabled=lambda: False,
            ),
        }
        for context in contexts:
            exec(compile(ast.Module(body=[context], type_ignores=[]), str(source), "exec"), scope)
        torch_call = next(kwargs for kwargs, _ in calls if "backend" in kwargs)
        self.assertEqual(torch_call["device_id"], "cuda:0")
        for _, env in calls:
            self.assertEqual(env["NCCL_NET"], "IB")
            self.assertEqual(env["RCCL_COMM_IB_HCA"], PP_HCA)
        self.assertEqual(os.environ["NCCL_NET"], "Socket")
        self.assertNotIn("RCCL_COMM_IB_HCA", os.environ)
        self.assertEqual(
            (INSTALLED / "sglang/srt/distributed/usb4_group_env.py").read_bytes(),
            (Path(__file__).parent / "group_env.py").read_bytes(),
        )


class Preflight(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for hca in ("usb4_rdma0", "usb4_rdma1", "usb4_rdma5", "usb4_rdma6"):
            port = self.root / "class/infiniband" / hca / "ports/1"
            (port / "gids").mkdir(parents=True)
            (port / "state").write_text("4: ACTIVE\n")
            (port / "link_layer").write_text("InfiniBand\n")
            (port / "gids/0").write_text("fe80:0000:0000:0000:0200:5442:5852:4253\n")

    def cables(self, host):
        for port, peer in zip(("0-2", "1-2"), PEERS[host]):
            path = self.root / "bus/thunderbolt/devices" / port
            path.mkdir(parents=True, exist_ok=True)
            (path / "device_name").write_text(peer + "\n")

    def test_all_hosts(self):
        for rank, host in enumerate(HOSTS):
            self.cables(host)
            check(rank, host, self.root)

    def test_old_rank_order_rejected(self):
        self.cables("strix-3")
        with self.assertRaises(ValueError):
            check(2, "strix-3", self.root)

    def test_recabling_rejected(self):
        self.cables("strix-1")
        (self.root / "bus/thunderbolt/devices/0-2/device_name").write_text("strix-3")
        with self.assertRaises(ValueError):
            check(0, "strix-1", self.root)

    def test_inactive_rail_rejected(self):
        self.cables("strix-1")
        (self.root / "class/infiniband/usb4_rdma6/ports/1/state").write_text("1: DOWN\n")
        with self.assertRaises(ValueError):
            check(0, "strix-1", self.root)


if __name__ == "__main__":
    unittest.main()
