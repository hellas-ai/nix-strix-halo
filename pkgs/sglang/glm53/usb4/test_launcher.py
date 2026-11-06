"""Exercise the actual shell launcher with model/engine fixtures, without HIP."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

node_script = Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    model = root / "model"
    (model / "_staging").mkdir(parents=True)
    (model / "weight").write_bytes(b"fixture")
    (model / "_staging/verified.json").write_text(json.dumps({
        "revision": "fixture", "bytes": 7,
        "files": [{"path": "weight", "size": 7}],
    }))
    preflight = root / "preflight.py"
    preflight.write_text("print('{}')\n")
    record = root / "record"
    record.write_text(
        f"#!{sys.executable}\nimport os,sys,json\n"
        "print(json.dumps({'args':sys.argv[1:],'env':dict(os.environ)}))\n"
    )
    record.chmod(0o755)
    env = dict(os.environ, GLM_MODEL_PATH=str(model), GLM_MODEL_REVISION="fixture",
               GLM_MODEL_BYTES="7", GLM_MODEL_FILES="1", GLM_PYTHON=sys.executable,
               GLM_SGLANG_BIN=str(record), GLM_USB4_PREFLIGHT=str(preflight),
               NCCL_SOCKET_IFNAME="eno1", GLOO_SOCKET_IFNAME="eno1",
               GLM_NNODES="4", HOME=str(root))
    for mode in ("tcp", "usb4-tp2pp2"):
        env["GLM_TRANSPORT"] = mode
        # An inherited override must not leak into WORLD.
        env["RCCL_COMM_IB_HCA"] = "bad"
        output = subprocess.run(["bash", str(node_script), "0"], env=env, text=True,
                                capture_output=True, check=True)
        assert output.stderr == "", output.stderr
        result = json.loads(output.stdout)
        args = result["args"]
        values = result["env"]
        assert args[0] == "serve"
        assert args[args.index("--tp-size") + 1] == ("2" if mode == "usb4-tp2pp2" else "4")
        assert args[args.index("--dtype") + 1] == "bfloat16"
        assert args[args.index("--kv-cache-dtype") + 1] == "bfloat16"
        assert "--disable-custom-all-reduce" in args
        assert values["NCCL_SOCKET_IFNAME"] == values["GLOO_SOCKET_IFNAME"] == "eno1"
        if mode == "usb4-tp2pp2":
            assert args[args.index("--pp-size") + 1] == "2"
            assert args[args.index("--ep-size") + 1] == "2"
            assert "--disable-cuda-graph" in args and "--disable-overlap-schedule" in args
            assert values["NCCL_IB_DISABLE"] == "0"
            assert values["NCCL_NET_GDR_LEVEL"] == "0"
            assert values["SGLANG_DSV41_MSAR"] == "0"
            assert values["NCCL_NET"] == "Socket"
            assert values["NCCL_COMM_BLOCKING"] == "1"
            assert values["TORCH_NCCL_USE_COMM_NONBLOCKING"] == "0"
            assert "RCCL_COMM_IB_HCA" not in values
        else:
            assert "--pp-size" not in args and "--ep-size" not in args
            assert values["NCCL_IB_DISABLE"] == "1"
        print(f"{mode}: launcher argument and environment checks passed")
