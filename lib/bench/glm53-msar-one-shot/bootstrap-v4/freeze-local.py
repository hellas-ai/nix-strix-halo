#!/usr/bin/env python3
"""Source checks by default. Root may freeze a fresh local v4; no lease or child."""
import argparse,importlib.util,json,shutil,sys
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('v3supervisor',HERE/'bootstrap-supervisor-v4.py');M=importlib.util.module_from_spec(s);s.loader.exec_module(M)
def prepare(freeze=False):
 assert not M.F.exists() and not M.F.is_symlink()
 assert M.sha(HERE/'bootstrap-parent-v4.py')==M.PARENT_SHA and M.sha(HERE/'remote-guardian.py')==M.GUARDIAN_SHA
 assert M.sha(M.OPS)==M.OPS_SHA and M.sha(M.COMPILE)==M.COMPILE_SHA and M.sha(M.EXE)==M.EXE_SHA
 cpu=M.read(M.COMPILE);library=cpu['library_build_profile']
 assert all(M.sha(HERE/n)==pin for n,pin in cpu['sources'].items())
 assert M.sha(cpu['library'])==cpu['library_sha256'] and M.sha(library['derivation'])==library['derivation_sha256']
 P=M.load('v3plan',HERE/'bootstrap-parent-v4.py')
 plan=P.local_plan(argparse.Namespace(label=M.LABEL,bootstrap_only=True,include_256=False))[3]
 manifest={'schema':'GLM53_MSAR_TCP_BOOTSTRAP_FROZEN_V4',
  'files':{n:M.sha(HERE/n)for n in sorted(M.FILES)},
  'external_pins':{str(M.OPS):M.OPS_SHA,str(M.COMPILE):M.COMPILE_SHA,str(M.EXE):M.EXE_SHA,
   cpu['library']:cpu['library_sha256'],library['derivation']:library['derivation_sha256']}}
 data=json.dumps(manifest,sort_keys=True,indent=2)+'\n'
 if freeze:
  M.F.mkdir(mode=0o700)
  for n in sorted(M.FILES):shutil.copyfile(HERE/n,M.F/n)
  with (M.F/'manifest.json').open('x')as f:f.write(data)
  assert {p.name for p in M.F.iterdir()}==M.FILES|{'manifest.json'}
  assert all(M.sha(M.F/n)==pin for n,pin in manifest['files'].items())
 return {'schema':'GLM53_MSAR_TCP_BOOTSTRAP_FREEZE_PREPARATION_V4',
  'status':'LOCAL_FROZEN_ONLY'if freeze else'LOCAL_SOURCE_CHECKS_ONLY','out':str(M.F),
  'prospective_manifest_sha256':M.hashlib.sha256(data.encode()).hexdigest(),'inventory':manifest,
  'source_plan':plan,'lease_or_child_opened':False,'peer_or_gpu_action':False}
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--freeze',action='store_true');a=p.parse_args()
 print(json.dumps(prepare(a.freeze),sort_keys=True,indent=2))
