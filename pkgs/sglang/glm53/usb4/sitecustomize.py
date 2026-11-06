"""Load one wheel-matched HIP/HSA and the USB4 RCCL before torch imports."""

import os
import sys

_own = os.path.join(
    sys.base_prefix, "lib", f"python{sys.version_info[0]}.{sys.version_info[1]}",
    "site-packages", "sitecustomize.py",
)
if os.path.exists(_own):
    with open(_own) as _f:
        exec(compile(_f.read(), _own, "exec"))

if os.environ.get("GLM_TRANSPORT") == "usb4-tp2pp2":
    try:
        import ctypes
        import site

        site.addsitedir(os.environ["GLM_USB4_WHEEL_SITE"])
        import rocm_sdk

        # HSA is a dependency of the wheel's HIP library, not an SDK
        # preload shortname. Loading HIP first resolves both from the wheel.
        rocm_sdk.preload_libraries("amd_comgr", "amdhip64")
        rocm_sdk._ALL_CDLLS["rccl"] = ctypes.CDLL(
            os.environ["SGLANG_NCCL_SO_PATH"], mode=ctypes.RTLD_GLOBAL
        )
    except BaseException as error:
        print("GLM_USB4_BOOTSTRAP_FATAL " + repr(error), file=sys.stderr, flush=True)
        os._exit(78)
