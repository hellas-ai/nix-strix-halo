#!/usr/bin/env python3
"""CPU checks of KDA weight placement and checkpoint loading; no GPU.

The default preserves the historical ixij patch check. Package builds set
GLM53_KDA_INSTALLED_SOURCE to test the methods they actually install.
"""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
RUNTIME = Path('/nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20')
SITE = RUNTIME / 'lib/python3.13/site-packages'
INSTALLED_SOURCE = os.environ.get('GLM53_KDA_INSTALLED_SOURCE')
if INSTALLED_SOURCE:
    SITE = Path(INSTALLED_SOURCE).parent
PATCH = ROOT / 'pkgs/sglang/glm53/patches/0065-glm53-target-kda-column-weight.patch'
FLAG = 'SGLANG_GLM53_KDA_COLUMN_WEIGHT'
PINS = {
    'sglang/srt/models/glm5_next.py': 'afe5b646d915a3705e251ea6c9e73dfab55b8ded560b2117388e16fcefaeeb4c',
    'sglang/srt/layers/linear.py': '4d6cda3bf7b69403c3a4d11d6884eb825e474b4bc49277cf02f42b79f0f4cc47',
    'sglang/srt/layers/quantization/unquant.py': '9f071f09eba9522e8d2b3e26fa0f12c0a6564da22b8062d5c8a12df9db4202bb',
}


def method(source, cls, name):
    tree = ast.parse(source)
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    return next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == name)


def execute(node, namespace):
    node = copy.deepcopy(node)
    tree = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    exec(compile(tree, '<actual-installed-method>', 'exec'), namespace)
    return namespace[node.name]


def patched_sources():
    if INSTALLED_SOURCE:
        return {name: (SITE / name).read_text() for name in
                ('sglang/srt/models/glm5_next.py', 'sglang/srt/layers/quantization/unquant.py')}
    for name, expected in PINS.items():
        assert hashlib.sha256((SITE / name).read_bytes()).hexdigest() == expected
    with tempfile.TemporaryDirectory(prefix='glm53-kda-column-cpu-') as temporary:
        root = Path(temporary)
        for name in ('sglang/srt/models/glm5_next.py', 'sglang/srt/layers/quantization/unquant.py'):
            destination = root / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((SITE / name).read_bytes())
        subprocess.run(['patch', '--batch', '--fuzz=0', '-p1', '-i', str(PATCH)], cwd=root,
                       check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return {name: (root / name).read_text() for name in
                ('sglang/srt/models/glm5_next.py', 'sglang/srt/layers/quantization/unquant.py')}


class KDAColumnCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        torch.set_num_threads(4)
        assert not torch.cuda._initialized
        def forbidden(*args, **kwargs):
            raise AssertionError('GPU initialization or selection forbidden')
        cls.gpu_traps = [patch.object(torch.cuda, name, forbidden) for name in
                         ('_lazy_init', 'init', 'set_device', 'current_device', 'is_available')]
        for trap in cls.gpu_traps:
            trap.start()
        cls.sources = patched_sources()
        cls.process_node = method(cls.sources['sglang/srt/layers/quantization/unquant.py'],
                                  'UnquantizedLinearMethod', 'process_weights_after_loading')
        ctor = method(cls.sources['sglang/srt/models/glm5_next.py'], 'Glm5NextDecoderLayer', '__init__')
        cls.attention_branch = next(n for n in ctor.body if isinstance(n, ast.If)
                                   and ast.unparse(n.test) == 'self.is_linear_attn')
        cls.loader_node = method((SITE / 'sglang/srt/layers/linear.py').read_text(),
                                 'MergedColumnParallelRepeatedLinear', 'weight_loader')
        # This subclass substitutes only the placement predicate. All actual
        # allocation, transpose, Parameter.data assignment and copy_ are CPU Torch.
        class HIPPlacementOnCPU(torch.nn.Parameter):
            @property
            def is_cuda(self):
                return True
        cls.CPUParameter = HIPPlacementOnCPU

    @classmethod
    def tearDownClass(cls):
        assert not cls.torch.cuda._initialized
        for trap in reversed(cls.gpu_traps):
            trap.stop()

    def process(self, layer, hip=True, aiter=False, flag='1', cutedsl=False):
        ns = dict(torch=self.torch, _is_hip=hip, _is_cpu=False,
                  logger=SimpleNamespace(info=lambda *args: None),
                  _is_cpu_amx_available=False, _use_aiter=aiter,
                  get_bf16_gemm_backend=lambda: SimpleNamespace(is_cutedsl=lambda: cutedsl),
                  get_bool_env_var=lambda name: os.environ.get(name) == '1')
        fn = execute(self.process_node, ns)
        with patch.dict(os.environ, {FLAG: flag}):
            fn(None, layer)

    def mark(self, *, nextn=False, linear=True, fused=True, model='glm5_next_text', flag='1'):
        def attention(**kwargs):
            return SimpleNamespace(do_fuse_qkvbfg=fused, fused_qkvbfg_a_proj=SimpleNamespace())
        owner = SimpleNamespace(is_linear_attn=linear, hidden_size=4096)
        config = SimpleNamespace(model_type=model, hidden_size=4096, rms_norm_eps=1e-5,
                                 num_attention_heads=64, qk_nope_head_dim=256, qk_rope_head_dim=0,
                                 v_head_dim=256, q_lora_rank=1536, kv_lora_rank=512,
                                 rope_theta=10000, rope_scaling=None, max_position_embeddings=1048576)
        # Execute the complete actual KDA branch; the full-attention branch is
        # not part of this placement check and is source-verified unchanged below.
        node = copy.deepcopy(self.attention_branch)
        node.orelse = []
        ns = dict(self=owner, config=config, is_nextn=nextn, layer_id=0, quant_config=None,
                  prefix='model.layers.0', os=os, Glm5NextLinearAttention=attention)
        with patch.dict(os.environ, {FLAG: flag}):
            exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
                         '<actual-decoder-KDA-branch>', 'exec'), ns)
        return getattr(getattr(owner, 'self_attn', None), 'fused_qkvbfg_a_proj', None)

    def test_target_marker_scope_and_off(self):
        self.assertTrue(self.mark()._glm53_kda_target_column_layout)
        for arguments in ({'nextn': True}, {'fused': False}, {'model': 'other'}, {'flag': '0'}):
            self.assertFalse(hasattr(self.mark(**arguments), '_glm53_kda_target_column_layout'))
        self.assertIsNone(self.mark(linear=False))

    @unittest.skipIf(INSTALLED_SOURCE, 'historical before/after source comparison; installed behavior checked below')
    def test_source_only_delta_and_draft_constructor(self):
        old = method((SITE / 'sglang/srt/models/glm5_next.py').read_text(),
                     'Glm5NextDecoderLayer', '__init__')
        new = method(self.sources['sglang/srt/models/glm5_next.py'], 'Glm5NextDecoderLayer', '__init__')
        stripped = copy.deepcopy(new)
        branch = next(n for n in stripped.body if isinstance(n, ast.If)
                      and ast.unparse(n.test) == 'self.is_linear_attn')
        self.assertEqual(len(branch.body), 2)
        branch.body.pop()
        self.assertEqual(ast.dump(old, include_attributes=False), ast.dump(stripped, include_attributes=False))
        original_process = method((SITE / 'sglang/srt/layers/quantization/unquant.py').read_text(),
                                  'UnquantizedLinearMethod', 'process_weights_after_loading')
        process = copy.deepcopy(self.process_node)
        self.assertEqual(len(process.body), 2)
        process.body.pop()
        self.assertEqual(ast.dump(original_process, include_attributes=False), ast.dump(process, include_attributes=False))
        self.assertEqual(ast.dump(method((SITE / 'sglang/srt/layers/quantization/unquant.py').read_text(),
                                         'UnquantizedLinearMethod', 'apply'), include_attributes=False),
                         ast.dump(method(self.sources['sglang/srt/layers/quantization/unquant.py'],
                                         'UnquantizedLinearMethod', 'apply'), include_attributes=False))
        for name, cls in [('sglang/srt/models/deepseek_nextn.py', 'DeepseekModelNextN'),
                          ('sglang/srt/models/glm5_next_nextn.py', 'Glm5NextForConditionalGenerationNextN')]:
            tree = ast.parse((SITE / name).read_text())
            owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
            if cls == 'DeepseekModelNextN':
                calls = [n for n in ast.walk(owner) if isinstance(n, ast.Call)
                         and ast.unparse(n.func) == 'DeepseekV2DecoderLayer']
                self.assertEqual(len(calls), 1)
                self.assertTrue(next(k.value.value for k in calls[0].keywords if k.arg == 'is_nextn'))
            else:
                self.assertEqual([ast.unparse(n) for n in owner.bases], ['DeepseekV3ForCausalLMNextN'])

    def test_off_and_ineligible_have_no_tensor_access(self):
        class NoTensor:
            _glm53_kda_target_column_layout = True
            @property
            def weight(self):
                raise AssertionError('ineligible path touched weight')
        for arguments in ({'flag': '0'}, {'hip': False}, {'aiter': True}, {'cutedsl': True}):
            self.process(NoTensor(), **arguments)
        self.process(SimpleNamespace())  # unmarked, including same-shape unrelated layers

    def test_all_BF16_codes_parameter_attrs_and_idempotent_storage(self):
        torch = self.torch
        bits = (torch.arange(6416 * 4096, dtype=torch.int32) % 65536).to(torch.int16).view(6416, 4096)
        layer = torch.nn.Module()
        layer.register_parameter('weight', self.CPUParameter(bits.view(torch.bfloat16), requires_grad=False))
        layer._glm53_kda_target_column_layout = True
        weight = layer.weight
        sentinel_loader = lambda *args: None
        weight.input_dim, weight.output_dim, weight.weight_loader = 1, 0, sentinel_loader
        old_pointer = weight.data_ptr()
        self.process(layer)
        self.assertIs(layer.weight, weight)
        self.assertEqual(weight.stride(), (1, 6416))
        self.assertNotEqual(weight.data_ptr(), old_pointer)
        self.assertTrue(torch.equal(weight.detach().view(torch.int16), bits))
        self.assertIs(weight.weight_loader, sentinel_loader)
        self.assertEqual((weight.input_dim, weight.output_dim, weight.requires_grad), (1, 0, False))
        self.assertEqual(set(layer._parameters), {'weight'})
        self.assertEqual(set(layer._buffers), set())
        self.assertEqual(weight.untyped_storage().nbytes(), 6416 * 4096 * 2)
        pointer = weight.data_ptr()
        self.process(layer)
        self.assertEqual(weight.data_ptr(), pointer)

    def test_actual_checkpoint_shard_loader_after_repack(self):
        torch = self.torch
        layer = SimpleNamespace(weight=self.CPUParameter(torch.zeros((6416, 4096), dtype=torch.bfloat16), requires_grad=False),
                                _glm53_kda_target_column_layout=True, output_partition_sizes=[2048, 2048, 2048, 16, 128, 128],
                                num_column_parallel=4, tp_rank=2)
        layer.weight.output_dim = 0
        loader = execute(self.loader_node, dict(torch=torch, Parameter=torch.nn.Parameter))
        layer.weight.weight_loader = loader
        self.process(layer)
        pointer = layer.weight.data_ptr()
        expected = torch.empty((6416, 4096), dtype=torch.bfloat16)
        offset = 0
        for shard, count in enumerate(layer.output_partition_sizes):
            values = torch.arange(count * 4 if shard < 4 else count, dtype=torch.int16).view(-1, 1).expand(-1, 4096).clone()
            values = (values + shard * 100).view(torch.bfloat16)
            loader(layer, layer.weight, values, shard)
            wanted = values.narrow(0, 2 * count, count) if shard < 4 else values
            expected[offset:offset + count].copy_(wanted)
            offset += count
        self.process(layer)
        self.assertEqual(layer.weight.data_ptr(), pointer)
        self.assertEqual(layer.weight.stride(), (1, 6416))
        self.assertTrue(torch.equal(layer.weight.detach().view(torch.int16), expected.view(torch.int16)))
        self.assertIs(layer.weight.weight_loader, loader)

    def test_shape_dtype_placement_and_unrelated_weight_exclusions(self):
        torch = self.torch
        for shape, dtype, parameter in [((4096, 2048), torch.bfloat16, self.CPUParameter),
                                        ((6416, 4096), torch.float16, self.CPUParameter),
                                        ((6416, 4096), torch.bfloat16, torch.nn.Parameter)]:
            weight = parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
            layer = SimpleNamespace(weight=weight, _glm53_kda_target_column_layout=True)
            pointer, stride = weight.data_ptr(), weight.stride()
            self.process(layer)
            self.assertEqual((weight.data_ptr(), weight.stride()), (pointer, stride))

    @unittest.skipIf(INSTALLED_SOURCE, 'historical model snapshot is not a package build input')
    def test_source_configuration_count(self):
        path = Path('/models/GLM-5.3-Flash-FP8/config.json')
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         'bb8f01c42cb92a52ca72e65afb4d5bd8d11aef083cd210e8de25dfb904f23e9f')
        config = json.loads(path.read_text())['text_config']
        fn = execute(method((SITE / 'sglang/srt/configs/glm5_next.py').read_text(),
                            'Glm5NextTextConfig', 'is_kda_layer'), {})
        owner = SimpleNamespace(linear_attn_config=config['linear_attn_config'])
        layers = [i for i in range(config['num_hidden_layers']) if fn(owner, i)]
        self.assertEqual(len(layers), 34)
        local_rows = (3 * 64 * 128 + 64) // 4 + 2 * 128
        self.assertEqual(local_rows, 6416)
        self.assertEqual(len(layers) * local_rows * 4096 * 2, 1787035648)


if __name__ == '__main__':
    unittest.main()
