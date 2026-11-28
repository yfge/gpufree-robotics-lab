"""Preserve completed trials and explicitly mark the incomplete graph stress."""
import json
from pathlib import Path
import mujoco
from native_smoke import load_model

root=Path(__file__).resolve().parents[1]
rows=json.loads((root/'artifacts/g1-throughput/progress.json').read_text())
assert len(rows)==12 and all(len(r['seconds'])==5 and r['all_worlds_finite'] for r in rows)
for row in rows:row['provenance']='artifacts/g1-throughput/progress.json'
model,_,path=load_model('g1')
report={'model':str(path),'mujoco':mujoco.__version__,'steps_per_trial':256,'warmup_steps':16,'trials':5,
        'timestep':model.opt.timestep,'solver_iterations':model.opt.iterations,'ls_iterations':model.opt.ls_iterations,
        'integrator':int(model.opt.integrator),'rows':rows,'graph_stress_accepted':False,
        'incomplete_graph_worlds':[32,128,512,2048],
        'failure_logs':[f'artifacts/g1-throughput{suffix}.log' for suffix in ('','-r2','-r3','-r4','-r5')],
        'scope':'Passive fixed home control; robot can fall. Physics only; excludes policy, reward, reset and rendering. Each listed row completed five trials. Incomplete graph configurations are not assigned throughput.',
        'concurrency':'Measurements ran without other training jobs; later diagnostics used separate processes.'}
out=root/'artifacts/g1-throughput-recorded';out.mkdir(exist_ok=True)
(out/'result.json').write_text(json.dumps(report,indent=2))
print(json.dumps({'completed_rows':len(rows),'graph_stress_accepted':False,'incomplete_graph_worlds':report['incomplete_graph_worlds']}))
