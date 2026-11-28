"""Reproduce the random-init curriculum; no external policy is downloaded."""
import argparse
import datetime
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['full','quick'],default='full')
    p.add_argument('--prefix',default='g1-scratch-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    a=p.parse_args();assert re.fullmatch(r'[a-zA-Z0-9_-]+',a.prefix)
    (ROOT/'artifacts').resolve().mkdir(parents=True,exist_ok=True)
    directory=ROOT/'artifacts'/f'{a.prefix}-pipeline';directory.mkdir(exist_ok=False)
    shutil.copy2(__file__,directory/'runner.py')
    status={'mode':a.mode,'goal':'Random weights to 10 seconds of walking; no pretrained actor',
            'commands':[],'complete':False,'walking_accepted':False}
    def run(script,*args):
        command=[sys.executable,str(ROOT/'scripts'/script),*map(str,args)]
        status['commands'].append({'script':script,'args':list(map(str,args)),'exit_code':None})
        (directory/'pipeline.json').write_text(json.dumps(status,indent=2))
        print('GPUFree stage:',script,*map(str,args),flush=True)
        result=subprocess.run(command,cwd=ROOT)
        status['commands'][-1]['exit_code']=result.returncode
        (directory/'pipeline.json').write_text(json.dumps(status,indent=2))
        result.check_returncode()
    run('doctor.py','--out',str(directory.relative_to(ROOT)/'preflight.json'))
    run('verify_model.py')
    base=['--mode','scratch','--optimizer','foreach','--defer-render']
    pilot=f'artifacts/{a.prefix}-pilot';standing=f'artifacts/{a.prefix}-v1'
    gait=f'artifacts/{a.prefix}-v3';native=f'artifacts/{a.prefix}-native-training'
    evaluation=f'artifacts/{a.prefix}-native-evaluation'
    run('g1_locomotion_train.py',*base,'--physics','cpu','--recipe','legged12-v1','--worlds',128,
        '--steps',32768 if a.mode=='full' else 16384,'--seed',125,'--out',pilot)
    if a.mode=='full':
        run('g1_locomotion_train.py',*base,'--physics','cpu','--recipe','legged12-v1','--worlds',256,
            '--rollout-steps',64,'--batch-size',1024,'--epochs',5,'--steps',4194304,'--seed',125,
            '--resume',pilot+'/policy.zip','--out',standing)
        run('g1_locomotion_train.py',*base,'--physics','cpu','--recipe','legged12-v3','--worlds',256,
            '--rollout-steps',64,'--batch-size',1024,'--epochs',5,'--steps',8388608,'--seed',127,
            '--entropy-coef',.01,'--reset-log-std',-.9,'--resume',standing+'/policy.zip','--out',gait)
    else:gait=pilot
    run('g1_locomotion_train.py',*base,'--physics','musa','--recipe','legged12-v3' if a.mode=='full' else 'legged12-v1',
        '--worlds',128 if a.mode=='full' else 8,'--rollout-steps',64,'--batch-size',512,'--epochs',5,
        '--steps',65536 if a.mode=='full' else 1024,'--seed',129,'--learning-rate',.0001,
        '--entropy-coef',.001,'--reset-log-std',-1.5,'--resume',gait+'/policy.zip','--out',native)
    run('verify_scratch_lineage.py','--training',native)
    run('g1_locomotion_evaluate.py','--policy',native+'/policy.zip','--seed',20261204,'--out',evaluation)
    result=json.loads((ROOT/evaluation/'result.json').read_text())
    if result['walking_10s_episodes_passed']==10:
        run('verify_walking_evidence.py','--run',evaluation,'--training',native)
        status['walking_accepted']=True
    else:print('This run did not meet walking acceptance. All trajectories and failures are retained.',flush=True)
    run('render_walking_run.py','--run',pilot,'--label','before')
    run('g1_walking_dashboard.py','--run',native,'--evaluation',evaluation,'--initial',pilot)
    status.update(complete=True,training_run=native,evaluation_run=evaluation,dashboard='web/'+Path(native).name+'.html')
    (directory/'pipeline.json').write_text(json.dumps(status,indent=2))
    print(json.dumps(status,indent=2))

if __name__=='__main__':main()
