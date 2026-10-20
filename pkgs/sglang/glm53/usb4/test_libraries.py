"""Verify the real bootstrap and torch share RCCL/HIP/HSA, with GPUs hidden."""

import ctypes
import json
import os
from pathlib import Path

import rocm_sdk
import torch

paths = {
    line.split()[-1]
    for line in Path("/proc/self/maps").read_text().splitlines()
    if "/" in line
}
libraries = {
    name: sorted(path for path in paths if name in Path(path).name)
    for name in ("librccl.so", "libamdhip64.so", "libhsa-runtime64.so")
}
assert libraries["librccl.so"] == [
    str(Path(os.environ["SGLANG_NCCL_SO_PATH"]).resolve())
], libraries
for name in ("libamdhip64.so", "libhsa-runtime64.so"):
    assert len(libraries[name]) == 1, libraries
    assert "therock-python-wheels" in libraries[name][0], libraries
assert torch.cuda.device_count() == 0
assert os.environ["ROCP_TOOL_LIBRARIES"] == ""
version = ctypes.c_int()
rccl = rocm_sdk._ALL_CDLLS["rccl"]
assert rccl.ncclGetVersion(ctypes.byref(version)) == 0
assert ctypes.CDLL("librccl.so.1")._handle == rccl._handle
print(json.dumps({
    "torch": torch.__version__, "rccl_version": version.value,
    "gpu_count": 0, "libraries": libraries,
}, indent=2))
