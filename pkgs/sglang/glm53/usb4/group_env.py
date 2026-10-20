"""Communicator-local USB4 routing for the four-host TP2 x PP2 candidate.

Port of cf6b1151's VLLM_NCCL_ENV_BY_GROUP mechanism. RCCL captures its
RCCL_COMM_IB_HCA map during communicator initialization, not on every call.
The caller must initialize the torch communicator eagerly inside this context.
The process-wide default remains Socket for WORLD/control collectives.
"""

import json
import logging
import os
import threading
from contextlib import contextmanager

_lock = threading.RLock()
_logger = logging.getLogger(__name__)


def group_env(group_name, ranks):
    raw = os.environ.get("SGLANG_NCCL_ENV_BY_GROUP")
    if not raw:
        return {}
    config = json.loads(raw)
    if not isinstance(config, dict):
        raise ValueError("SGLANG_NCCL_ENV_BY_GROUP must be an object")
    entries = config.get(group_name, [])
    if not isinstance(entries, list):
        raise ValueError(f"Invalid NCCL group entries: {group_name}")
    for entry in entries:
        if entry["ranks"] == list(ranks):
            env = entry["env"]
            if not isinstance(env, dict) or set(env) != {"NCCL_NET", "RCCL_COMM_IB_HCA"}:
                raise ValueError("Group environment requires NCCL_NET and RCCL_COMM_IB_HCA")
            if env["NCCL_NET"] != "IB" or not isinstance(env["RCCL_COMM_IB_HCA"], str):
                raise ValueError("USB4 groups must explicitly use IB and an HCA allow-list")
            return env
    # A new multi-rank data group must never silently fall back to LAN.
    if len(ranks) > 1 and group_name != "world":
        raise ValueError(f"No USB4 HCA mapping for {group_name} ranks {ranks}")
    return {}


@contextmanager
def nccl_env_for_group(group_name, ranks):
    overrides = group_env(group_name, ranks)
    with _lock:
        previous = {key: os.environ.get(key) for key in overrides}
        try:
            os.environ.update(overrides)
            if overrides:
                _logger.info("USB4 group %s ranks %s: %s", group_name, ranks, overrides)
            yield bool(overrides)
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
