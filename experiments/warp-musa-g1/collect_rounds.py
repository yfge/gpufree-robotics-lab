"""Build a factual round ledger from retained run records, including failures."""
from pathlib import Path
import argparse,json,hashlib

p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args()
root=Path(a.root);rows=[]
for run in sorted(root.glob('r*')):
    if not run.is_dir() or not (run/'arguments.json').exists():continue
    args=json.loads((run/'arguments.json').read_text())
    result=json.loads((run/'result.json').read_text()) if (run/'result.json').exists() else {}
    progress=json.loads((run/'progress.json').read_text()) if (run/'progress.json').exists() else {}
    exitfile=root/(run.name+'-exit.json');launchfile=root/(run.name+'-launch.json')
    exitinfo=json.loads(exitfile.read_text()) if exitfile.exists() else {}
    launch=json.loads(launchfile.read_text()) if launchfile.exists() else {}
    code=[{'file':str(x.relative_to(run)),'sha256':hashlib.sha256(x.read_bytes()).hexdigest()} for x in sorted((run/'code').glob('*.py'))]
    rows.append({'round':run.name,'parameters':args,'completed':result.get('complete',False),'check':result.get('check',False),
        'evaluation_only':result.get('evaluation_only',False),'exit':exitinfo,'physical_gpu':launch.get('physical_gpu'),
        'steps_this_round':result.get('steps_this_round',progress.get('steps_this_round')),
        'steps_total':result.get('steps_total',progress.get('steps_total')),
        'walking_10s_passed':result.get('walking_10s_episodes_passed'),
        'source_snapshot':code,'videos':[json.loads(x.read_text()) for x in sorted(run.glob('*-video.json'))]})
report={'provider':'GPUFree','backend':'MooreThreads/mujoco_warp_musa','rounds':rows}
(root/'rounds.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'rounds':len(rows),'output':str(root/'rounds.json')}))
