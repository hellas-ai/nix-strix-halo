"""Build the deployed SGLang GLM-5.3 TP model on a GPU-less CPU host.

The ROCm runtime probes a GPU at import time; this module answers those probes
with a gfx1151 description so the unmodified model, quantization and weight
loader code can run on CPU. Tensor-parallel groups are thread-local proxies,
so one process can hold every rank's model and drive their loaders in threads.
"""

import threading

import torch
import triton
from triton.backends.compiler import GPUTarget


class _Props:
    gcnArchName = "gfx1151"
    name = "AMD Radeon 8060S"
    major, minor = 11, 5
    total_memory = 128 << 30
    multi_processor_count = 20
    warp_size = 32


torch.cuda.get_device_properties = lambda *a, **k: _Props()
torch.cuda.is_available = lambda: True
torch.cuda.device_count = lambda: 1
torch.cuda.get_device_capability = lambda *a, **k: (11, 5)
torch.cuda.current_device = lambda: 0
torch.cuda.get_device_name = lambda *a, **k: _Props.name


class _Driver:
    def get_current_target(self):
        return GPUTarget("hip", "gfx1151", 32)

    def get_active_torch_device(self):
        return torch.device("cpu")

    def get_current_device(self):
        return 0

    def get_current_stream(self, *a):
        return 0

    def is_active(self):
        return True


triton.runtime.driver.set_active(_Driver())

from sglang.srt.configs.load_config import LoadConfig  # noqa: E402
from sglang.srt.configs.model_config import ModelConfig  # noqa: E402
import sglang.srt.distributed.parallel_state as ps  # noqa: E402
from sglang.srt.model_loader import loader as L  # noqa: E402
from sglang.srt.model_loader.weight_utils import default_weight_loader  # noqa: E402
from sglang.srt.models.deepseek_common.deepseek_weight_loader import (  # noqa: E402
    DeepseekV2WeightLoaderMixin,
)
from sglang.srt.runtime_context import get_context, get_parallel  # noqa: E402

# The resolved arguments of the deployed native TP4 launch (server-info.json of
# native-nextn2), restricted to those that shape the model or its loaders.
SERVER_FIELDS = dict(
    tp_size=4,
    dtype="bfloat16",
    language_only=True,
    weight_loader_disable_mmap=True,
    moe_runner_backend="triton",
    disable_shared_experts_fusion=True,
    attention_backend="dsa",
    linear_attn_backend="triton",
    fp8_gemm_runner_backend="triton",
    kv_cache_dtype="bfloat16",
    speculative_algorithm="EAGLE",
    speculative_eagle_topk=1,
    speculative_num_steps=1,
    speculative_num_draft_tokens=2,
)

_local = threading.local()


class _Group:
    """Stand-in GroupCoordinator; TP-wide groups answer with this thread's rank."""

    def __init__(self, size, per_thread):
        self.world_size = size
        self.ranks = list(range(size))
        self._per_thread = per_thread
        self.local_rank = 0
        self.device_group = self.cpu_group = None

    @property
    def rank_in_group(self):
        return _local.rank if self._per_thread else 0

    rank = rank_in_group

    @property
    def is_first_rank(self):
        return self.rank_in_group == 0

    @property
    def is_last_rank(self):
        return self.rank_in_group == self.world_size - 1


def set_rank(rank):
    _local.rank = rank


def publish(model_path, tp_size):
    fields = dict(SERVER_FIELDS, model_path=model_path, tp_size=tp_size)
    server_args = get_context().override_server_args(**fields).install()
    tp = _Group(tp_size, True)
    one = _Group(1, False)
    ps._WORLD = ps._TP = ps._ATTN_TP = ps._MOE_TP = tp
    ps._MOE_EP = ps._MOE_DP = ps._ATTN_CP = ps._PP = ps._DCP = one
    # Capture the load-time state: post_load_weights runs after loading, in the
    # new loader exactly as in the stock path, so it must not run here.
    DeepseekV2WeightLoaderMixin.post_load_weights = lambda self, *a, **k: None
    return server_args


def parallel_identity():
    p = get_parallel()
    return dict(
        tp_size=p.tp_size,
        tp_rank=p.tp_rank,
        attn_tp_size=p.attn_tp_size,
        moe_tp_size=p.moe_tp_size,
        moe_ep_size=p.moe_ep_size,
        pp_size=p.pp_size,
    )


def build_model(server_args, draft):
    """Construct the target or NextN draft model with lazily allocated CPU storage."""
    model_config = ModelConfig.from_server_args(server_args, is_draft_model=draft)
    load_config = LoadConfig(load_format="auto")
    quant_config = L._get_quantization_config(model_config, load_config)
    with L.set_default_torch_dtype(model_config.dtype), torch.device("cpu"):
        return L._initialize_model(model_config, load_config, quant_config)


def wrap_weight_loaders(model, on_call):
    """Route every parameter's weight loader through on_call(name, param, loader, args, kwargs)."""
    for name, param in model.named_parameters():
        loader = getattr(param, "weight_loader", default_weight_loader)

        def wrapped(*args, _name=name, _loader=loader, **kwargs):
            return on_call(_name, _loader, args, kwargs)

        if isinstance(getattr(type(param), "weight_loader", None), property):
            param._weight_loader = wrapped
        else:
            param.weight_loader = wrapped


# safetensors dtype names of the checkpoint and of the model parameters.
DTYPES = {
    "F8_E4M3": torch.float8_e4m3fn,
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "I64": torch.int64,
    "I32": torch.int32,
    "U8": torch.uint8,
}
DTYPE_NAMES = {v: k for k, v in DTYPES.items()}
