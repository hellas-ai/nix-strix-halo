"""Ordinary already-compiled host metadata; no native API or library load."""
import hashlib
import json
from pathlib import Path


def sha(raw): return hashlib.sha256(raw).hexdigest()


class CompiledEvidence:
    def __init__(self): self.kernels = {}; self.unavailable = set()

    def record(self, role, kernel):
        assert role in ('baseline', 'metadata', 'paired')
        if kernel is None:
            self.unavailable.add(role)
            return
        key = (role, id(kernel))
        assert key in self.kernels or len(self.kernels) < 12, 'COMPILED_SPECIALIZATION_BOUND'
        self.kernels[key] = kernel

    def wrap(self, role, handle):
        owner = self
        class ObservedHandle:
            def __getitem__(self, grid):
                invoke = handle[grid]
                def launch(*args, **kwargs):
                    result = invoke(*args, **kwargs)
                    owner.record(role, result)
                    return result
                return launch
        return ObservedHandle()

    def publish(self, out):
        out = Path(out)
        directory = out/'compiler'; directory.mkdir(exist_ok=True)
        rows = []; total = 0
        for (role, unused), kernel in self.kernels.items():
            attributes = {}
            metadata = getattr(kernel, 'metadata', None)
            for name, obj in (('n_regs', kernel), ('n_spills', kernel), ('shared', metadata), ('num_warps', metadata)):
                value = getattr(obj, name, None) if obj is not None else None
                if value is None:
                    attributes[name] = dict(status='UNAVAILABLE', value=None)
                else:
                    assert type(value) is int and 0 <= value <= 1048576, 'COMPILED_ATTRIBUTE_DOMAIN'
                    attributes[name] = dict(status='OBSERVED_HOST_ATTRIBUTE', value=value)
            artifacts = {}; asm = getattr(kernel, 'asm', {})
            assert isinstance(asm, dict), 'COMPILED_ASM_TYPE'
            for kind in ('amdgcn', 'hsaco'):
                value = asm.get(kind)
                if value is None:
                    artifacts[kind] = dict(status='UNAVAILABLE', ref=None)
                    continue
                assert type(value) is (str if kind == 'amdgcn' else bytes), 'COMPILED_ARTIFACT_TYPE'
                raw = value.encode() if isinstance(value, str) else value
                assert 0 < len(raw) <= 16*1024*1024, 'COMPILED_ARTIFACT_BOUND'
                total += len(raw); assert total <= 64*1024*1024, 'COMPILED_TOTAL_BYTES_BOUND'
                name = role+'-'+sha(raw)+'.'+kind; path = directory/name
                if path.exists():
                    assert path.is_file() and not path.is_symlink() and path.read_bytes() == raw, 'COMPILED_ARTIFACT_CHANGED'
                else:
                    with path.open('xb') as file: file.write(raw)
                artifacts[kind] = dict(status='OBSERVED_COMPILE_ARTIFACT', ref=dict(path='compiler/'+name, sha256=sha(raw), bytes=len(raw)))
            rows.append(dict(role=role, attributes=attributes, artifacts=artifacts))
        rows.sort(key=lambda row:json.dumps(row,sort_keys=True))
        return dict(schema='GLM53_MOE_COMPILED_HOST_EVIDENCE_V1', kernels=rows, unavailable_launch_result_roles=sorted(self.unavailable),
            occupancy='UNASSESSED', native_counters_used=False, extra_native_queries=False,
            bytes_bound=64*1024*1024, specialization_bound=12)
