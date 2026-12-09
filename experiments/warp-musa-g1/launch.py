"""Launch only this experiment's owned process group and GPU telemetry."""
from pathlib import Path
import datetime,json,os,subprocess,sys

root=Path(__file__).resolve().parent
base=Path(os.environ.get('GPUFREE_BACKEND_ROOT','/root/gpufree-data/mujoco-warp-s4000-20261208T102100Z')).resolve()
assert (base/'.venv/bin/python').is_file(), f'Missing backend environment: {base}'
env=os.environ.copy()
env.update(PATH='/usr/local/musa/bin:'+env['PATH'],LD_LIBRARY_PATH='/usr/local/musa/lib:'+env.get('LD_LIBRARY_PATH',''),MUSA_VISIBLE_DEVICES='0',WARP_CACHE_PATH=str(base/'cache/warp'),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1')
env.pop('PYTHONPATH',None)
args=sys.argv[1:]
gpu='0'
if '--gpu' in args:
    i=args.index('--gpu');gpu=args[i+1];del args[i:i+2]
    assert gpu in ['0','1']
env['MUSA_VISIBLE_DEVICES']=gpu
assert '--out' in args
out=Path(args[args.index('--out')+1])
assert not out.exists()
log_path=root/(out.name+'.log')
script=root/(out.name+'-owned-job.py')
script.write_text('''from pathlib import Path
import subprocess,json,time,threading,os
root=Path(__file__).resolve().parent
cmd=COMMAND
target=Path(OUTPUT)
gpu=root/(target.name+'-gpu.jsonl')
stop=threading.Event()
def record():
 while not stop.is_set():
  result=subprocess.run(['mthreads-gmi'],capture_output=True,text=True)
  with gpu.open('a') as f:f.write(json.dumps({'unix_time':time.time(),'returncode':result.returncode,'stdout':result.stdout})+'\\n')
  stop.wait(30)
t=threading.Thread(target=record,daemon=True);t.start()
try:
 p=subprocess.Popen(cmd,cwd=root)
 rc=p.wait()
finally:
 stop.set();t.join(timeout=10)
(root/(target.name+'-exit.json')).write_text(json.dumps({'exit_code':rc,'finished_at':time.time()}))
'''.replace('COMMAND',repr([str(base/'.venv/bin/python'),str(root/'train.py'),*args])).replace('OUTPUT',repr(str(out))))
with log_path.open('wb') as log:
    proc=subprocess.Popen([sys.executable,str(script)],cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
record={'pid':proc.pid,'process_group':proc.pid,'physical_gpu':int(gpu),'started_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'args':args,'log':str(log_path),'experiment_root':str(root)}
(root/(out.name+'-launch.json')).write_text(json.dumps(record,indent=2))
print(json.dumps(record))
