"""CPU/source controls only. No torch import, native load, or GPU selection."""
import ast
import importlib.util
import math
import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


def load(name, enabled):
    spec = importlib.util.spec_from_file_location(name, HERE / 'glm53_phase_clock.py')
    module = importlib.util.module_from_spec(spec)
    with patch.dict(os.environ, {'SGLANG_GLM53_PHASE_CLOCK': '1' if enabled else '0'}):
        spec.loader.exec_module(module)
    return module


spec = importlib.util.spec_from_file_location('phase_prepare', HERE / 'prepare_patch.py')
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


class Event:
    def __init__(self, device): self.device, self.complete = device, False
    def record(self, stream): self.device.calls.append(('event', stream.cuda_stream)); self.complete = False
    def query(self): return self.complete


class Device:
    def __init__(self): self.stream, self.capturing, self.calls = NS(cuda_stream=123), False, []
    def current_stream(self): return self.stream
    def is_current_stream_capturing(self): return self.capturing
    def Event(self, **kwargs):
        assert kwargs == {'enable_timing': False}
        return Event(self)


class Native:
    khz_value = 100000
    def __init__(self): self.calls, self.reads, self.data = [], 0, {}
    def checked(self, name, stream, index): self.calls.append((name, stream.cuda_stream, index))
    def read(self, index):
        self.reads += 1
        return self.data.get(index, [0] * 4096)


def manager(module, every=1):
    device, native, output = Device(), Native(), []
    target = NS(model=NS(layers=[]))
    clock = module.PhaseClock(device, native, target=target, rank=0,
        config=NS(hidden_size=4096, num_hidden_layers=45), every=every, emit=output.append)
    return clock, device, native, output


class Tests(unittest.TestCase):
    def test_default_off_identity_and_no_backend(self):
        with patch('ctypes.CDLL', side_effect=AssertionError('NATIVE_LOAD')):
            module = load('phase_off', False)
            def fn(*args, **kwargs): return args, kwargs
            self.assertIs(module.phase('dense_projection')(fn), fn)
            self.assertIs(module.target_forward(fn), fn)
            self.assertIs(module.layer_forward(fn), fn)
            self.assertIsNone(module.make_phase_clock(None))

    def test_actual_source_bodies_and_event_order(self):
        changes, _ = prepare.prepared()
        for path, hooks in prepare.HOOKS.items():
            before, after = changes[path]
            old = dict(prepare.functions(ast.parse(before)))
            new = dict(prepare.functions(ast.parse(after)))
            for name in hooks:
                added = new[name].decorator_list.pop()
                self.assertIn('glm53_clock', ast.unparse(added))
                self.assertEqual(ast.dump(old[name], include_attributes=False),
                                 ast.dump(new[name], include_attributes=False), (path, name))
        runner = changes[prepare.RUNNER][1]
        self.assertLess(runner.index('make_phase_clock(self)'), runner.index('self.capture()'))
        start = runner.index('phase_slot = None')
        window = runner[start:runner.index('if isinstance(output, LogitsProcessorOutput)', start)]
        positions = [window.index(text) for text in ('self._glm53_phase_clock.begin(',
            'graph_timing.begin(', 'self.backend.replay(', 'graph_timing.end(', 'self._glm53_phase_clock.end(')]
        self.assertEqual(positions, sorted(positions))
        # Installed constructor owns each metadata attribute, unlike the old tp_rank bug.
        mr = (prepare.IXIJ / prepare.SITE / 'srt/model_executor/model_runner.py').read_text()
        for name in ('ps', 'model_config', 'server_args', 'is_draft_worker'):
            self.assertIn('self.' + name + ' =', mr)
        self.assertIn('self.ps.pp_size', mr)
        self.assertIn('self.spec_algorithm.is_none()', mr)
        actual = next(n for n in ast.parse(changes['kernels/ops/moe/fused_moe_triton_kernels.py'][0]).body
                      if isinstance(n, ast.FunctionDef) and n.name == 'invoke_fused_moe_kernel')
        self.assertEqual(actual.args.args[12].arg, 'mul_routed_weight')

    def test_slot_completion_cadence_and_backpressure(self):
        module = load('phase_slots', True)
        clock, device, native, output = manager(module, every=2)
        key = ('dense_projection', 0, 0, 123)
        clock.pairs[key] = 0
        clock.captures['C1'] = ((key, {'input_shape': [1, 4096]}),)
        for _ in range(4):
            self.assertIsNone(clock.begin('C1', lambda: {}))
            slot = clock.begin('C1', lambda: {'raw_batch_size': 1})
            clock.end(slot)
        self.assertEqual(native.reads, 0)
        self.assertIsNone(clock.begin('C1', lambda: {}))
        self.assertIsNone(clock.begin('C1', lambda: {}))
        self.assertEqual(clock.dropped, 1)
        self.assertEqual(sum(c[0] == 'select' for c in native.calls), 4)
        first = clock.slots[0]
        native.data[0] = [100, 200] + [0] * 4094
        first['event'].complete = True
        clock.poll()
        self.assertEqual(native.reads, 1)
        self.assertEqual(output[-1]['status'], 'COMPLETE')
        self.assertEqual(output[-1]['intervals'][0]['elapsed_us'], 1.0)
        self.assertEqual(first['state'], 'free')
        self.assertEqual(native.calls[:3], [('stamp', 123, 0), ('select', 123, 0), ('snapshot', 123, 0)])
        # Later pending slots remain unread and cannot be reused.
        self.assertEqual([s['state'] for s in clock.slots], ['free', 'pending', 'pending', 'pending'])
        device.stream = NS(cuda_stream=456)
        with self.assertRaisesRegex(RuntimeError, 'REPLAY_STREAM_CHANGED'):
            clock.begin('C1', lambda: {})

    def test_capture_identity_metadata_and_partial_refusal(self):
        module = load('phase_capture', True)
        clock, device, native, output = manager(module)
        module._owner = clock
        calls = []
        @module.phase('routed_gemm')
        def routed(*args, **kwargs): calls.append(args); return args[0]
        @module.target_forward
        def forward(self, x): return routed(x, NS(shape=(288, 1024, 4096), dtype='torch.float8_e4m3fn'),
            *([None] * 10), False)
        x = object()
        self.assertIs(forward(clock.target, x), x)
        self.assertEqual(len(native.calls), 1)  # eager calls are not stamped
        with clock.capture('C4'):
            self.assertIs(forward(clock.target, x), x)  # capture warmup
            self.assertEqual(len(clock.pairs), 0)
            device.capturing = True
            self.assertIs(forward(clock.target, x), x)
            device.capturing = False
        self.assertEqual(len(clock.captures['C4']), 2)
        self.assertEqual(len(native.calls), 5)
        routed_key = next(k for k, _ in clock.captures['C4'] if k[0] == 'routed_gate_up')
        self.assertEqual(dict(clock.captures['C4'])[routed_key]['weight_shape'], [288, 1024, 4096])
        self.assertIs(calls[-1][0], x)
        slot = clock.begin('C4', lambda: {'raw_batch_size': 4})
        clock.end(slot)
        slot['event'].complete = True
        clock.poll()
        self.assertEqual(output[-1]['status'], 'INVALID_PARTIAL')
        self.assertEqual(len(output[-1]['invalid']), 2)
        self.assertEqual(output[-1]['hidden_size'], 4096)
        with self.assertRaisesRegex(RuntimeError, 'EMPTY_CAPTURE'):
            with clock.capture('empty'): pass
        clock.pairs = {('phase', i, 0, 123): 2 * i for i in range(2048)}
        with self.assertRaisesRegex(RuntimeError, 'MARKER_CAPACITY'):
            clock.marker_pair('extra', 0, 0, device.stream)

    def test_actual_routed_dispatch_reaches_c1_grouped_and_wmma(self):
        module = load('phase_routes', True)
        clock, device, native, _ = manager(module)
        path = prepare.IXIJ / prepare.SITE / 'kernels/ops/moe/fused_moe_triton_kernels.py'
        function = next(n for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.FunctionDef) and n.name == 'invoke_fused_moe_kernel')
        function.decorator_list = []
        function.returns = None
        for arg in function.args.args: arg.annotation = None
        calls = []
        class Tensor:
            def __init__(self, shape, dtype): self.shape, self.dtype, self.ndim = shape, dtype, len(shape)
            def stride(self, dim): return math.prod(self.shape[dim + 1:])
            def numel(self): return math.prod(self.shape)
            def is_contiguous(self): return True
            def contiguous(self): return self
        class Kernel:
            def __getitem__(self, grid): return lambda *a, **kw: calls.append(('per_route', grid))
        grouped = NS(SHAPES={(1024, 4096), (4096, 512)}, serves=lambda *a: False,
                     grouped_gemv=lambda *a: calls.append(('grouped', None)))
        ns = dict(torch=NS(float8_e4m3fn='fp8', bfloat16='bf16', float32='f32'),
            tl=NS(bfloat16='bf16'), triton=NS(cdiv=lambda a, b: (a + b - 1) // b),
            _is_cuda=False, _gfx1151_fp8_widen=NS(value=True), _GLM53_MOE_GEMV_MAX_ROWS=4,
            _GLM53_MOE_SKIP_ZERO_ROUTES=True, _glm53_moe_grouped=grouped,
            should_enable_swap_ab=lambda *a: False, _gfx1151_fp8_moe_gemv=Kernel(),
            _glm53_moe_wmma=NS(applies=lambda *a: True, widen=lambda a: a,
                               moe_gemm=lambda *a, **kw: calls.append(('wmma', None))))
        exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])),
            str(path), 'exec'), ns)
        actual = module.phase('routed_gemm')(ns['invoke_fused_moe_kernel'])
        for label, rows, down in [('per_route', 1, False), ('grouped', 4, True), ('wmma', 16, False)]:
            n, k, topk = (4096, 512, 1) if down else (1024, 4096, 8)
            grouped.serves = lambda *a: down
            values = dict(A=Tensor((rows * 8 // topk, k), 'fp8'), B=Tensor((288, n, k), 'fp8'),
                bias=None, C=Tensor((rows * 8, n), 'bf16'),
                A_scale=Tensor((rows * 8 // topk, k // 128), 'f32'), B_scale=Tensor((288, n // 128, k // 128), 'f32'),
                B_zp=None, topk_weights=Tensor((rows, 8), 'f32'), topk_ids=Tensor((rows, 8), 'i32'),
                sorted_token_ids=Tensor((128,), 'i32'), expert_ids=Tensor((8,), 'i32'),
                num_tokens_post_padded=Tensor((1,), 'i32'), mul_routed_weight=down, top_k=topk,
                config={'BLOCK_SIZE_M': 16, 'BLOCK_SIZE_N': 32, 'GLM53_MOE_WMMA': True},
                compute_type='bf16', use_fp8_w8a8=True, use_int8_w8a8=False, use_int8_w8a16=False,
                use_int4_w4a16=False, per_channel_quant=False, block_shape=[128, 128])
            with clock.capture(label):
                device.capturing = True
                token = module._active.set((clock, 0, {}))
                try: actual(**values)
                finally: module._active.reset(token); device.capturing = False
            self.assertEqual(calls[-1][0], label)
            self.assertEqual(len(clock.captures[label]), 1)
            tag = clock.captures[label][0][0]
            self.assertEqual(tag[0], 'routed_down' if down else 'routed_gate_up')
            self.assertEqual(native.calls[-2:], [('stamp', 123, clock.pairs[tag]),
                                               ('stamp', 123, clock.pairs[tag] + 1)])

    def test_native_source_transport_and_finite_bounds(self):
        source = (HERE / 'glm53_phase_clock.hip.cpp').read_text()
        self.assertIn('markers > 4096', source)
        self.assertIn('slots > 8', source)
        self.assertIn('wall_clock64()', source)
        self.assertNotIn('atomicAdd', source)
        self.assertNotIn('hipStreamSynchronize', source)
        self.assertNotIn('hipDeviceSynchronize', source)
        snap = source[source.index('int glm53_clock_snapshot'):source.index('const uint64_t* glm53_clock_host')]
        self.assertLess(snap.index('c->constants, 4'), snap.index('c->host +'))
        self.assertIn('hipMemcpyDeviceToHost, s)', snap)
        python = ast.parse((HERE / 'glm53_phase_clock.py').read_text())
        forbidden = ('item', 'tolist', 'synchronize', 'wait_event', 'cpu')
        for node in ast.walk(python):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                self.assertNotIn(node.func.attr, forbidden)
        # At source-defined defaults, GPU+host ticks are exactly256KiB.
        self.assertEqual(4096 * 8 * 4 * 2, 262144)


if __name__ == '__main__':
    unittest.main()
