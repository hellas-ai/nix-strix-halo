"""Read-only cable/device checks; never initializes HIP or claims the GPU lock."""

import json
from pathlib import Path
import socket
import sys

HOSTS = ("strix-1", "strix-2", "strix-4", "strix-3")
PEERS = {
    "strix-1": ("strix-4", "strix-2"),
    "strix-2": ("strix-3", "strix-1"),
    "strix-4": ("strix-1", "strix-3"),
    "strix-3": ("strix-2", "strix-4"),
}
TP_HCA = "=usb4_rdma5:1,usb4_rdma6:1"
PP_HCA = "=usb4_rdma0:1,usb4_rdma1:1"


def group_config():
    tp = [
        {"ranks": ranks, "env": {"NCCL_NET": "IB", "RCCL_COMM_IB_HCA": TP_HCA}}
        for ranks in ([0, 1], [2, 3])
    ]
    return {
        **{name: tp for name in ("tp", "attention_tp", "moe_ep", "moe_tp")},
        "pp": [
            {"ranks": ranks, "env": {"NCCL_NET": "IB", "RCCL_COMM_IB_HCA": PP_HCA}}
            for ranks in ([0, 2], [1, 3])
        ],
    }


def check(rank, host, sysfs=Path("/sys")):
    if not 0 <= rank < 4 or host != HOSTS[rank]:
        raise ValueError(f"USB4 rank {rank} must use host order {HOSTS}, got {host}")
    for port, peer in zip(("0-2", "1-2"), PEERS[host]):
        actual = (sysfs / "bus/thunderbolt/devices" / port / "device_name").read_text().strip()
        if actual != peer:
            raise ValueError(f"{host} {port}: expected {peer}, got {actual}")
    for hca in ("usb4_rdma0", "usb4_rdma1", "usb4_rdma5", "usb4_rdma6"):
        port = sysfs / "class/infiniband" / hca / "ports/1"
        if (port / "link_layer").read_text().strip() != "InfiniBand":
            raise ValueError(f"{hca}: expected native InfiniBand link layer")
        if (port / "state").read_text().strip() != "4: ACTIVE":
            raise ValueError(f"{hca}: port is not active")
        if not (port / "gids/0").read_text().strip().lower().startswith("fe80:"):
            raise ValueError(f"{hca}: expected link-local GID 0")


if __name__ == "__main__":
    check(int(sys.argv[1]), socket.gethostname().split(".")[0])
    print(json.dumps(group_config(), separators=(",", ":")))
