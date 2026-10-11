#!/usr/bin/env python3
"""CPU source rebind and temporary local preparation; no parent/native execution."""
import ast
import importlib.util
import copy
import fcntl
import hashlib
import io
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
import urllib.request
from contextlib import redirect_stdout
from unittest.mock import patch

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('kda_v2_recipe',HERE/'recipe.py')
R=importlib.util.module_from_spec(spec);spec.loader.exec_module(R)


class Recipe(unittest.TestCase):
    def test_explicit_serving_provider_inventory_is_optional_and_exact(self):
        original=json.loads(R.OLD_MANIFEST.read_bytes());self.assertEqual(R.validate_inventory(original),len(original['files']))
        names={'original-serving-configuration-before.json','original-serving-configuration-after.json',
               'original-serving-mapper.py','original-serving-launcher-provenance.json','original-serving-expected-environment.json'}
        marker=dict(enabled=True,evidence={str(i):dict(path=name,sha256='a'*64)for i,name in enumerate(sorted(names))})
        candidate=copy.deepcopy(original);candidate['files'].update({name:'a'*64 for name in names})
        self.assertEqual(R.validate_inventory(candidate,original_serving_provider=marker),len(original['files'])+5)
        with self.assertRaises(ValueError):R.validate_inventory(candidate)
        for mutate in [lambda m:m.__setitem__('enabled',False),lambda m:m['evidence']['0'].__setitem__('sha256','b'*64),
                       lambda m:m['evidence']['0'].__setitem__('path','unexpected.json')]:
            changed=copy.deepcopy(marker);mutate(changed)
            with self.assertRaises(ValueError):R.validate_inventory(candidate,original_serving_provider=changed)

    def test_actual_original_and_prepared_v2_inventory_no_magic_count(self):
        original=json.loads(R.OLD_MANIFEST.read_bytes())
        current=json.loads((R.FIXTURE/'manifest.json').read_bytes())
        self.assertEqual(R.validate_inventory(current),len(original['files']))
        self.assertEqual(len(original['files']),53)
        self.assertEqual(set(current['files']),R.expected_inventory())
        self.assertEqual(sum(k.startswith('capture/') for k in current['files']),12)
        self.assertEqual(sum(k.startswith('closed/') for k in current['files']),8)
        self.assertEqual(sum(k.startswith('component/') for k in current['files']),3)
        self.assertEqual(sum(k.startswith('trained/') for k in current['files']),20)
        self.assertEqual(sum('/' not in k for k in current['files']),10)
        bad=copy.deepcopy(current);bad['files'].pop('cpu.json')
        with self.assertRaisesRegex(ValueError,'COMPLETE_PRIVATE_INVENTORY'):R.validate_inventory(bad)
        bad=copy.deepcopy(current);bad['files']['extra.py']='a'*64
        with self.assertRaisesRegex(ValueError,'COMPLETE_PRIVATE_INVENTORY'):R.validate_inventory(bad)
        bad=copy.deepcopy(current);bad['files'].pop('cpu.json');bad['files']['extra.py']='a'*64
        with self.assertRaisesRegex(ValueError,'COMPLETE_PRIVATE_INVENTORY'):R.validate_inventory(bad)

    def test_actual_supervisor_pin_only_delta_and_no_stale_session(self):
        self.assertEqual(R.sha(R.OLD),R.OLD_SHA)
        constants=dict(FIXTURE=str(R.FIXTURE),MANIFEST_SHA='a'*64,PARENT_SHA='b'*64,PLAN_SHA='c'*64,
            LABEL=R.LABEL,ROOT_PREPARATION=str(R.PREPARATION),ROOT_PREPARATION_SHA='d'*64)
        text=R.rebind(R.OLD.read_text(),constants,99999)
        compile(text,'source_only_v2_test','exec')
        self.assertIn("prepared['launch']['session_id'] == 99999",text)
        self.assertNotIn(' == 12080',text)
        self.assertNotIn('kda-boundary-replay-root-fixture-v1',text)
        self.assertNotIn("LABEL = 'codex-kda-boundary-replay-v1'",text)
        before={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(R.OLD.read_text()).body if isinstance(n,ast.FunctionDef)}
        after={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)}
        self.assertEqual(before.keys(),after.keys())
        for name in before.keys()-{'verify_sources'}:self.assertEqual(before[name],after[name])
        self.assertEqual(len(constants),7)
        python=next(ast.literal_eval(n.value) for n in ast.parse(R.OLD.read_text()).body if isinstance(n,ast.Assign)
            and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='PYTHON')
        self.assertEqual(R.source_recipe()['root_owned_live_argv'][0],python)
        for session in (12080,0,True):
            with self.assertRaises(ValueError):R.rebind(R.OLD.read_text(),constants,session)
        with self.assertRaises(ValueError):R.rebind(R.OLD.read_text().replace(' == 12080',' == 12081'),constants,99999)

    def test_prepare_dynamic_component_hashes_and_unbound_default(self):
        # These exact pins belong to the completed historical recipe, rather
        # than today's optional packed source. Read its immutable Git blob.
        historical=subprocess.run(['git','cat-file','blob','365988a7d838bbea77ac6fbcc1be85f77f2ee47b'],
            cwd=R.ROOT_W,check=True,capture_output=True).stdout
        self.assertEqual(hashlib.sha256(historical).hexdigest(),R.PREPARE_SHA)
        text=historical.decode()
        self.assertNotIn('9d4b045a2313d7a7',text)
        self.assertIn("for name in ('component.py','reference.py')",text)
        self.assertIn("shutil.copyfile(COMPONENT/name,out/'component'/name)",text)
        self.assertIn("plan['files']",text)
        component=R.FIXTURE/'component/component.py'
        self.assertEqual(R.sha(component),R.NEW_COMPONENT_SHA)
        plan=R.EXPERIMENTS/'glm53-kda-boundary-replay-v1/plan.json'
        self.assertEqual(R.sha(plan),R.source_recipe()['invariant_pins']['source_component_plan_sha256'])
        receipt=R.source_recipe()
        self.assertIsNone(receipt['preparation_receipt_sha256']);self.assertIsNone(receipt['preparation_actual_session'])
        self.assertTrue(receipt['no_fixture_copy_or_native_or_network_or_lease_actions'])
        with patch.object(R,'sha',side_effect=AssertionError('READ_BEFORE_BINDING')):
            with self.assertRaises(ValueError):R.emit(None,R.SUPERVISOR)
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)

    def test_packed_rebind_actual_supervisor_ast_and_refusals(self):
        source=R.OLD.read_text()
        constants=dict(FIXTURE='/tmp/cpu-packed-fixture',MANIFEST_SHA='a'*64,PARENT_SHA='b'*64,PLAN_SHA='c'*64,
            LABEL='codex-cpu-packed',ROOT_PREPARATION='/tmp/cpu-preparation.json',ROOT_PREPARATION_SHA='d'*64,
            HELPER_SHA='e'*64,GUARDIAN_SHA='f'*64)
        text=R.packed_rebind(source,constants,99999);baseline=ast.parse(source);updated=ast.parse(text)
        original_assignments={n.targets[0].id:n for n in baseline.body if isinstance(n,ast.Assign)
            and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)}
        originals={n.name:n for n in baseline.body if isinstance(n,ast.FunctionDef)}
        for i,node in enumerate(updated.body):
            if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id in constants:
                updated.body[i]=copy.deepcopy(original_assignments[node.targets[0].id])
            elif isinstance(node,ast.FunctionDef) and node.name=='verify_sources':
                site=next(n for n in ast.walk(node) if isinstance(n,ast.Compare) and ast.unparse(n.left)=="prepared['launch']['session_id']")
                self.assertEqual(site.comparators[0].value,99999);site.comparators[0].value=12080
            elif isinstance(node,ast.FunctionDef) and node.name in ('plan','validate_report'):
                for call in [n for n in ast.walk(node) if isinstance(n,ast.Call) and ast.unparse(n.func)=='fetch.checked_local']:
                    self.assertEqual(node.name,'validate_report')
                    self.assertEqual([(k.arg,ast.unparse(k.value)) for k in call.keywords],[('raw_max','fetch.PACKED_RAW_MAX')])
                    call.keywords=[]
                for dictionary in [n for n in ast.walk(node) if isinstance(n,ast.Dict)]:
                    for j,key in enumerate(dictionary.keys):
                        if isinstance(key,ast.Constant) and key.value in ('runtime_copy','snapshots','bytes'):
                            dictionary.values[j]=copy.deepcopy(next(v for d in ast.walk(originals[node.name]) if isinstance(d,ast.Dict)
                                for k,v in zip(d.keys,d.values) if isinstance(k,ast.Constant) and k.value==key.value))
        self.assertEqual(ast.dump(baseline,include_attributes=False),ast.dump(updated,include_attributes=False))
        with self.assertRaisesRegex(ValueError,'SUPERVISOR_PINS'):R.packed_rebind(source,dict(constants,HELPER_SHA='bad'),99999)
        bad=dict(constants);bad.pop('GUARDIAN_SHA')
        with self.assertRaisesRegex(ValueError,'SUPERVISOR_PINS'):R.packed_rebind(source,bad,99999)
        with self.assertRaisesRegex(ValueError,'HELPER_GUARDIAN_SITES'):
            R.packed_rebind(source.replace('GUARDIAN_SHA =','ABSENT_GUARDIAN_SHA ='),constants,99999)
        for altered in (source.replace("'snapshots': 368","'snapshots': 367"),
                        source.replace("'ranks': rows, 'snapshots': 368, 'bytes': 551288832,",
                            "'ranks': rows, 'snapshots': 368, 'bytes': 551288832, 'duplicate': {'ranks': rows, 'snapshots': 368, 'bytes': 551288832,},")):
            with self.assertRaisesRegex(ValueError,'SAVED_COUNT_SITE'):R.packed_rebind(altered,constants,99999)
        fetch_call="fetch.checked_local(root, h.read(root / 'fetch-manifest.json'))"
        for altered in (source.replace(fetch_call,fetch_call[:-1]+', raw_max=1)'),
                        source.replace(fetch_call,'('+fetch_call+', '+fetch_call+')')):
            with self.assertRaisesRegex(ValueError,'SAVED_FETCH_BOUND_SITE'):R.packed_rebind(altered,constants,99999)


class PackedPreparation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source=R.EXPERIMENTS/'glm53-kda-boundary-replay-owned-v1/prepare.py'
        spec=importlib.util.spec_from_file_location('current_packed_preparer_test',source)
        cls.P=importlib.util.module_from_spec(spec);spec.loader.exec_module(cls.P)

    def binding(self):
        packet_path=R.ROOT_W/'lib/bench/results/glm53-nsr2-kda-packed-bridge-actual-v1.json'
        self.assertEqual(R.sha(packet_path),'b140e143ba711f49571c9c4fedcbdca7326c584b385cbd7bc896cc499723ffe9')
        packet=json.loads(packet_path.read_bytes());self.assertNotIn('run',packet)
        origin=packet['binding'];self.assertEqual(R.sha(origin['path']),origin['sha256'])
        original=json.loads(Path(origin['path']).read_bytes())
        binding=json.loads((self.P.HERE/'binding-source-proposal.json').read_bytes())
        binding.update(schema=self.P.PACKED_ROOT_SCHEMA,runtime=original['bindings']['runtime'],
            capture_root=str(Path(packet['identities']['path']).parent/'captures'),
            completed_capture={'packet':dict(path=str(packet_path),sha256=R.sha(packet_path)),
                **{k:packet[k] for k in ('closure','bound_manifest','capture_plan','identities','reader_report')},
                'terminal':packet['actual_terminal'],'chunks':packet['actual_chunks']})
        return binding

    def test_default_stdout_and_explicit_packed_refusals_before_copy(self):
        historical=subprocess.run(['git','cat-file','blob','365988a7d838bbea77ac6fbcc1be85f77f2ee47b'],
            cwd=R.ROOT_W,check=True,capture_output=True).stdout
        self.assertEqual(hashlib.sha256(historical).hexdigest(),R.PREPARE_SHA)
        namespace={'__file__':str(self.P.HERE/'prepare.py'),'__name__':'historical_preparer_default_test'}
        exec(compile(historical,str(self.P.HERE/'prepare.py'),'exec'),namespace)
        expected=io.StringIO();actual=io.StringIO()
        with patch.object(sys,'argv',['prepare.py']),redirect_stdout(expected):self.assertEqual(namespace['main'](),0)
        with patch.object(sys,'argv',['prepare.py']),redirect_stdout(actual):self.assertEqual(self.P.main(),0)
        self.assertEqual(actual.getvalue(),expected.getvalue())
        binding=self.binding()
        for changed in (dict(binding,schema='WRONG'),dict(binding,runtime=None),dict(binding,unexpected=True)):
            with patch.object(self.P,'checked',side_effect=AssertionError('READ_BEFORE_BINDING')):
                with self.assertRaisesRegex(ValueError,'UNBOUND_ROOT'):self.P.ready(changed)
        bad=copy.deepcopy(binding);bad['completed_capture']['identities']['sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'ROOT_INPUT_REFERENCE_PIN'):self.P.ready(bad)
        with self.assertRaisesRegex(ValueError,'ROOT_CAPTURE_LOCATION'):self.P.ready(dict(binding,capture_root='/tmp/not-original-captures'))
        with self.assertRaises(ValueError):self.P.ready(dict(binding,schema=self.P.ROOT_SCHEMA))
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)

    def test_actual_closed_packed_temporary_prepare_and_complete_private_layout(self):
        # Actual closed bytes and checkpoint shards; no synthetic passing native
        # report, permanent campaign namespace, native import or executable.
        binding=self.binding();packet=json.loads(Path(binding['completed_capture']['packet']['path']).read_bytes())
        checked_paths=[];original_sha=self.P.O.sha
        def observed_sha(path):checked_paths.append(str(Path(path)));return original_sha(path)
        with tempfile.TemporaryDirectory() as d,patch.object(self.P.O,'sha',side_effect=observed_sha),\
             patch.object(subprocess,'Popen',side_effect=AssertionError('NO_CHILDREN')),\
             patch.object(socket.socket,'connect',side_effect=AssertionError('NO_NETWORK')),\
             patch.object(urllib.request,'urlopen',side_effect=AssertionError('NO_HTTP')),\
             patch.object(fcntl,'flock',side_effect=AssertionError('NO_LEASE')):
            out=Path(d)/'private';output=io.StringIO()
            with redirect_stdout(output):self.P.prepare(binding,out)
            proof=json.loads(output.getvalue());self.assertEqual(proof['status'],'PREPARED_LOCAL_ONLY_NATIVE_UNQUALIFIED')
            self.assertIs(proof['native_or_network_or_lease_actions'],False)
            plan=json.loads((out/'plan.json').read_bytes());manifest=json.loads((out/'manifest.json').read_bytes())
            self.assertEqual(plan['schema'],self.P.O.PACKED_SCHEMA)
            self.assertEqual(plan['bounds'],json.loads((self.P.HERE/'plan-unbound.json').read_bytes())['bounds'])
            self.assertEqual(set(plan['bindings']['completed_capture']),set(binding['completed_capture']))
            self.assertEqual(set(manifest['files']),R.expected_inventory())
            self.assertEqual({str(p.relative_to(out)) for p in out.rglob('*') if p.is_file()}-{'manifest.json'},set(manifest['files']))
            self.assertTrue(all(R.sha(out/name)==pin for name,pin in manifest['files'].items()))
            self.assertEqual(sum(k.startswith('capture/') for k in manifest['files']),12)
            specs=plan['packed_replay']['per_rank'];self.assertEqual([s['rank'] for s in specs],list(range(4)))
            self.assertEqual([s['snapshot_count'] for s in specs],[76]*4)
            self.assertEqual([s['snapshot_bytes'] for s in specs],[227180544]*4)
            self.assertEqual(plan['output']['raw_bytes_total'],908722176)
            self.assertEqual([r['raw_bytes'] for r in plan['output']['per_rank']],[227180544]*4)
            legacy=json.loads((out/'component/plan.json').read_bytes())
            self.assertEqual(legacy['schema'],json.loads((self.P.COMPONENT/'plan.json').read_bytes())['schema'])
            self.assertTrue(all(s['bindings']==legacy['bindings'] and s['trained_parameter_binding']==legacy['bindings']['trained_parameters'] for s in specs))
            self.assertEqual(len(legacy['arithmetic_source_sha256']),12);self.assertEqual(len(legacy['parameter_source']['records']),20)
            self.assertTrue(all(s['status']=='ROOT_BOUND_SOURCE_INPUTS_ONLY_NATIVE_UNQUALIFIED' for s in specs))
            for key in ('arithmetic_source_sha256','parameter_source','source_selectors'):
                self.assertTrue(all(s[key]==legacy[key] for s in specs))
            self.assertTrue(set(packet['evidence_file_sha256']).issubset(set(checked_paths)))
            self.assertEqual(len(packet['evidence_file_sha256']),302)
            self.assertTrue(all(plan['bindings']['completed_capture'][k]['original_path']==binding['completed_capture'][k]['path'] for k in binding['completed_capture']))
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)


if __name__=='__main__':unittest.main(verbosity=2)
