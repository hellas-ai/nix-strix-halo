#!/usr/bin/env python3
"""Execute pinned eager-copy methods with actual ForwardBatch field declarations."""
import argparse
import ast
import copy
import dataclasses
import hashlib
import json
from pathlib import Path
import sys
import types
from types import SimpleNamespace as NS

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
FIELD = '    glm53_moe_decode_operands: Optional[dict] = None\n'
OLD_FORWARD_SHA = '931883a01b778f15ceacab1a5f453308c49a2f9f5bc8336ae2b47081b92468a8'
METHOD_PINS = {
    'srt/model_executor/runner/eager_runner.py': '9868a79ab6c7f637a88659caa6beba50006dba557ce916e65b940b13daf37683',
    'srt/model_executor/cuda_graph_buffer_registry.py': '585bdcbff8153ea7d48650843095fdfa3f8c9a57d9e933001240302763a58995',
}

def sha(value):
    return hashlib.sha256(value).hexdigest()

def compiled_fields(text, name):
    actual = next(n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == 'ForwardBatch')
    fields = [copy.deepcopy(n) for n in actual.body if isinstance(n, ast.AnnAssign)]
    # The real property used by the unchanged selected-layer producer gate.
    prop = next(copy.deepcopy(n) for n in actual.body if isinstance(n, ast.FunctionDef) and n.name == 'can_run_tbo')
    cls = ast.ClassDef(name='ForwardBatch', bases=[], keywords=[], body=fields+[prop],
                      decorator_list=[ast.Name(id='dataclass', ctx=ast.Load())])
    module = types.ModuleType(name)
    module.__dict__['dataclass'] = dataclasses.dataclass
    sys.modules[name] = module
    nodes = ast.parse('from __future__ import annotations').body+[cls]
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
                 '<actual-ForwardBatch-declarations-CPU>', 'exec'), module.__dict__)
    return module.ForwardBatch, actual, fields

def check(source, *, packet=None, prepared_forward=None, observer=None):
    source = Path(source)
    forward_name = 'srt/model_executor/forward_batch_info.py'
    checked = json.loads((HERE/'runtime-plan-unbound.json').read_bytes())['source_sha256']
    text = (source/forward_name).read_text()
    assert text.count(FIELD) == 1 and sha(text.encode()) == checked[forward_name]
    old_text = text.replace(FIELD, '')
    assert sha(old_text.encode()) == OLD_FORWARD_SHA, 'Reconstructed old class is not the actual v2 source'
    Old, old_class, old_fields = compiled_fields(old_text, 'CPU_MoE_v2_ForwardBatch')
    New, new_class, new_fields = compiled_fields(text, 'CPU_MoE_v3_ForwardBatch')
    assert len(old_fields) == 101 and len(new_fields) == 102
    field = next(n for n in new_fields if n.target.id == 'glm53_moe_decode_operands')
    assert ast.unparse(field.annotation) == 'Optional[dict]' and field.value.value is None
    assert [n.target.id for n in new_fields].index('glm53_moe_decode_operands') == \
           [n.target.id for n in new_fields].index('glm53_layer_input_capture')+1
    assert [ast.dump(n, include_attributes=False) for n in old_fields] == [
        ast.dump(n, include_attributes=False) for n in new_fields if n.target.id != 'glm53_moe_decode_operands']
    methods = []
    lines = {}
    for name, pin in METHOD_PINS.items():
        data = (source/name).read_bytes()
        assert sha(data) == pin == checked[name], 'Eager method source drift'
        wanted = 'load_batch' if name.endswith('eager_runner.py') else 'extract_buffer'
        node = next(n for n in ast.walk(ast.parse(data)) if isinstance(n, ast.FunctionDef) and n.name == wanted)
        methods.append(copy.deepcopy(node))
        lines[wanted] = [node.lineno, node.end_lineno]
    no_copy = False
    scope = dict(replace=dataclasses.replace, envs=NS(SGLANG_EAGER_INPUT_NO_COPY=NS(get=lambda: no_copy)))
    exec(compile(ast.fix_missing_locations(ast.Module(
        body=ast.parse('from __future__ import annotations').body+methods, type_ignores=[])),
        '<actual-eager-load-and-registry-extract-CPU>', 'exec'), scope)
    marker = object()
    if packet is None:
        packet = {'explicit_CPU_packet_surrogate': True}
    if prepared_forward is None:
        prepared_forward = NS(forward_mode=NS(is_decode=lambda: True), batch_size=1,
            input_ids=NS(shape=(1,)), req_pool_indices=marker, seq_lens_cpu=marker,
            positions=marker, attn_tp_sequence_sharded=False)
    m = prepared_forward.batch_size
    kwargs = dict(forward_mode=prepared_forward.forward_mode, batch_size=m,
        input_ids=prepared_forward.input_ids, req_pool_indices=prepared_forward.req_pool_indices,
        seq_lens=prepared_forward.seq_lens_cpu, out_cache_loc=marker,
        seq_lens_sum=sum(packet.get('seq_lens', [0])), positions=prepared_forward.positions,
        seq_lens_cpu=prepared_forward.seq_lens_cpu, attn_tp_sequence_sharded=False)
    calls = []
    def sliced(bs, tokens):
        assert bs == tokens == m
        return prepared_forward.input_ids
    # Actual extract_buffer executes its nonempty slot replacement path. CPU
    # fill/slot surrogates preserve semantic inputs, without copying a tensor.
    slot = NS(name='input_ids', enabled=True, buffer=marker, post_fill=None,
              copy_from_fb=True, source_fn=None, slice_for=sliced)
    registry = NS(_slots={'input_ids': slot})
    def fill(fwd, **options):
        assert options == dict(raw_bs=m, padded_bs=m, raw_num_tokens=m, padded_num_tokens=m, pp_proxy_tensors=None)
        calls.append(options)
    registry.fill_from = fill
    registry.extract_buffer = lambda **kw: scope['extract_buffer'](registry, **kw)
    runner = NS(_eager_registry=registry)
    result = {}
    copies = {}
    for version, cls in [('old_v2', Old), ('new_v3', New)]:
        original = cls(**kwargs)
        original.glm53_moe_decode_operands = packet
        original.glm53_layer_input_capture = marker
        rows = {}
        for lane in ('registry_extract', 'no_copy_replace'):
            no_copy = lane == 'no_copy_replace'
            before = len(calls)
            copied = scope['load_batch'](runner, original)
            assert copied is not original and copied.input_ids is prepared_forward.input_ids
            assert copied.glm53_layer_input_capture is marker
            assert len(calls)-before == (0 if no_copy else 1)
            kept = getattr(copied, 'glm53_moe_decode_operands', None)
            if version == 'old_v2':
                assert kept is None
                if observer is not None:
                    previous_writer = observer._writer
                    with observer.layer_context(3, copied):
                        assert observer._frame.get() is None
                    assert observer._writer is previous_writer
            else:
                assert kept is packet
            assert original.glm53_moe_decode_operands is packet
            rows[lane] = dict(different_ForwardBatch_object=True, packet_identity_preserved=kept is packet,
                declared_layer_capture_identity_preserved=True, actual_fill_calls=len(calls)-before)
            copies[(version, lane)] = copied
        result[version] = rows
    # Disabled/default metadata survives both real copy paths as None.
    for no_copy in (False, True):
        assert scope['load_batch'](runner, New(**kwargs)).glm53_moe_decode_operands is None
    report = dict(schema='GLM53_MOE_EAGER_DECLARED_FIELD_CPU_V3', status='PASS_ACTUAL_EAGER_COPY_SOURCE_REGRESSION',
        actual_declared_fields_old=101, actual_declared_fields_new=102,
        reconstructed_old_forward_sha256=OLD_FORWARD_SHA,
        source_sha256={forward_name: checked[forward_name], **METHOD_PINS}, source_lines=lines,
        lanes=result, producer_prepared_packet=observer is not None,
        old_packet_absence_bypasses_actual_layer_context=observer is not None,
        new_default_None_both_paths=True, input_slot_replacement_exercised=True,
        scope='Actual ForwardBatch field declarations/property compiled without mixin/imports; full unchanged load_batch/extract_buffer; CPU shape/fill/slot surrogates, no GPU copies',
        live_enablement_or_forward_execution='UNASSESSED', GPU_or_network_or_native_math=False)
    return report, copies[('new_v3', 'registry_extract')]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path)
    args = parser.parse_args()
    if args.source is None:
        report = dict(status='LOCAL_SOURCE_PLAN_ONLY', required='--source /absolute/patched/sglang', GPU_or_network=False)
    else:
        report, _ = check(args.source)
    print(json.dumps(report, sort_keys=True, indent=2))

if __name__ == '__main__':
    main()
