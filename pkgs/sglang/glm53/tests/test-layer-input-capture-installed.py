#!/usr/bin/env python3
"""Check installed diagnostic/source pins and the default-off import contract."""
import argparse
import builtins
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from unittest.mock import patch

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--source', type=Path, required=True)
p.add_argument('--plan', type=Path, required=True)
a = p.parse_args()
plan = json.loads(a.plan.read_bytes())
assert plan['schema'] == 'glm53-layer-input-capture-v1'
pins = plan['context_source_sha256'] | plan['applied_source_sha256']
for name, expected in pins.items():
    assert hashlib.sha256((a.source/name).read_bytes()).hexdigest() == expected, name

original_import = builtins.__import__
def cpu_import(name, *args, **kwargs):
    if name.split('.')[0] in ('torch', 'triton'):
        raise AssertionError('Disabled diagnostic imported a GPU package')
    return original_import(name, *args, **kwargs)

helper = a.source/'srt/managers/glm53_layer_input_capture.py'
with patch.dict(os.environ, {}, clear=True), patch('builtins.__import__', side_effect=cpu_import):
    spec = importlib.util.spec_from_file_location('installed_disabled_capture', helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.ENABLED is False and module._writer is None
    assert module.prepare(None, None, None) is None
    module.record(None, None, None, None)
    module.cache_metadata(None, None, None)
    assert module._writer is None
print('PASS: installed capture/context pins and disabled CPU-only import/calls')
