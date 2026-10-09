import hashlib,json,os,shutil,time,urllib.request
from pathlib import Path
SNAPSHOT='''
import hashlib,json,subprocess
from pathlib import Path
unit='glm53-serve.service'
subprocess.run(['systemctl','is-active','--quiet',unit],check=True)
pid=int(subprocess.check_output(['systemctl','show',unit,'-p','MainPID','--value'],text=True).strip())
assert pid>0
def birth():return int(Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19])
born=birth()
paths=sorted(p for p in Path('/run/systemd/system/glm53-serve.service.d').glob('*') if p.is_file())
assert not any(p.name=='99-glm53.conf' for p in paths),'Experimental99-glm53.conf must be absent'
dropins=[{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]
boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
assert birth()==born
print(json.dumps({'pid':pid,'birth':born,'boot':boot,'dropins':dropins}))
'''
def idle(output,timeout=5):
    with urllib.request.urlopen('http://strix-3:31041/v1/loads?include=core,spec',timeout=timeout) as response:
        data=json.load(response)
    # Preserve actual authoritative rows even when the following strict gate fails.
    output.write_text(json.dumps(data,indent=2)+'\n')
    loads=data.get('loads');keys=('num_running_reqs','num_waiting_reqs','num_waiting_uncached_tokens','num_active_tokens')
    assert isinstance(loads,list) and loads and all(isinstance(r,dict) and type(r.get(k)) is int and r[k]==0 for r in loads for k in keys),'Server busy or invalid authoritative loads'

def wait_idle(output,budget=15):
    """Bounded final zero gate; retain every observed load row and transport error."""
    deadline=time.monotonic()+budget;attempt=0;last=None
    while time.monotonic()<deadline:
        attempt+=1;sample=output.with_name(output.stem+f'-sample-{attempt:02d}.json')
        passed=False
        try:
            idle(sample,timeout=min(5,max(.001,deadline-time.monotonic())))
            passed=True
        except Exception as exc:last=exc
        if sample.exists():shutil.copy2(sample,output)
        row={'attempt':attempt,'passed':passed,'raw_file':sample.name if sample.exists() else None,
             'error':None if passed else type(last).__name__,'monotonic':time.monotonic()}
        with output.with_suffix('.samples.jsonl').open('a') as stream:
            stream.write(json.dumps(row)+'\n');stream.flush();os.fsync(stream.fileno())
        if passed:return
        remaining=deadline-time.monotonic()
        if remaining>0:time.sleep(min(.25,remaining))
    raise RuntimeError(f'Authoritative idle not proven within{budget}s: {type(last).__name__}')

def chat42(output,timeout=25):
    request=urllib.request.Request('http://strix-3:31041/v1/chat/completions',json.dumps({
        'model':'glm-5.3-flash','messages':[{'role':'user','content':'What is 6*7? Answer with just the number.'}],
        'temperature':0,'max_tokens':96}).encode(),{'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=timeout) as response:data=json.load(response)
    assert (data['choices'][0]['message'].get('content') or '').strip()=='42','Exact42 content required'
    output.write_text(json.dumps(data,indent=2)+'\n')
