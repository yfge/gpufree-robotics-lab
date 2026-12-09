"""Plan or execute the reconstructed successful curriculum, starting with random weights.

The historical experiment passed; this fresh-directory orchestrator is syntax/plan
checked only. It deliberately uses the validated Graph reset from stage 1 and stops
at the historical selected step counts instead of reproducing crashes/interrupts.
It does not promise identical tensors or successful cold-Pod convergence.
"""
from pathlib import Path
import argparse, json, os, subprocess, sys, time

STAGES = [
    # name, recipe, worlds, transitions, rollout, batch, lr, entropy, seed, reset-logstd
    ('r01','v3',256,65536,64,1024,3e-4,.01,225,None),
    ('r02','v3',256,1048576,64,1024,3e-4,.01,225,None),
    ('r04','v3',1024,4194304,64,2048,3e-4,.01,226,-.9),
    ('r07','v4',1024,8388608,32,1024,3e-4,.01,227,-.9),
    ('r10','v6',1024,8388608,32,1024,3e-4,.001,228,-1.8),
    ('r12-selected','v7',1024,4259840,32,1024,3e-4,.001,229,-1.8),
    ('r14','v7',1024,4194304,32,1024,3e-5,.001,230,None),
]

def plan(out_root, model, gpu):
    lab=Path(__file__).resolve().parent
    previous=None; rows=[]
    for name,recipe,worlds,steps,rollout,batch,lr,entropy,seed,std in STAGES:
        # Existing dashboard and weight audit discover round directories with r*.
        out=out_root/(name+'-'+out_root.name)
        args=['--gpu',str(gpu),'--out',str(out),'--model',str(model),'--worlds',str(worlds),
              '--steps',str(steps),'--rollout',str(rollout),'--batch',str(batch),'--epochs','5',
              '--lr',str(lr),'--entropy',str(entropy),'--seed',str(seed),
              '--recipe','legged12-'+recipe,'--reset-graph',
              '--note','Reconstructed random-root curriculum; fresh replay not yet acceptance-verified']
        if previous:args+=['--resume',str(previous/'policy.pt')]
        if std is not None:args+=['--reset-logstd',str(std)]
        rows.append({'name':name,'out':str(out),'new_transitions':steps,
                     'command':[sys.executable,str(lab/'launch.py'),*args]})
        previous=out
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out-root',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--gpu',type=int,choices=[0,1],default=0)
    p.add_argument('--execute',action='store_true',help='launch real training; default only prints plan')
    a=p.parse_args();root=a.out_root.resolve();rows=plan(root,a.model.resolve(),a.gpu)
    assert sum(x['new_transitions'] for x in rows)==30539776
    assert '--resume' not in rows[0]['command']
    if not a.execute:
        print(json.dumps({'executed':False,'total_transitions':30539776,'stages':rows},indent=2));return
    if root.exists():raise SystemExit('Refusing existing output directory: '+str(root))
    if not a.model.is_file():raise SystemExit('Missing G1 model: '+str(a.model))
    root.mkdir(parents=True)
    (root/'replay-plan.json').write_text(json.dumps(rows,indent=2))
    lab=Path(__file__).resolve().parent
    for row in rows:
        print('Launching',row['name'],flush=True)
        subprocess.run(row['command'],check=True)
        exit_file=lab/(Path(row['out']).name+'-exit.json')
        while not exit_file.exists():time.sleep(10)
        status=json.loads(exit_file.read_text())
        if status['exit_code']!=0:raise SystemExit(f"Stage {row['name']} failed; inspect its retained log")
        if not (Path(row['out'])/'policy.pt').is_file():raise SystemExit('Missing final checkpoint')
    print('Curriculum finished. Run two fresh-process evaluations; training completion is not acceptance.',flush=True)

if __name__=='__main__':main()
