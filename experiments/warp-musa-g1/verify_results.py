"""Independent numerical audit of retained first episodes, including failed ones."""
import argparse,json
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser();p.add_argument('--run',required=True)
p.add_argument('--label',choices=['before','after','reloaded'],required=True)
a=p.parse_args();root=Path(a.run)
rows=json.loads((root/f'{a.label}-evaluation.json').read_text())
raw=np.load(root/f'{a.label}-trajectories.npz')
raw={k:raw[k] for k in ("qpos","qvel","time","feet")}
result=[]
for row in rows:
    i=row['environment'];n=row['steps']
    q=raw['qpos'][:n,i];v=raw['qvel'][:n,i];t=raw['time'][:n,i];feet=raw['feet'][:n,i]
    assert len(q)==n
    clock_error=float(np.max(np.abs(t-np.arange(1,n+1)*.02)))
    finite=bool(np.isfinite(q).all() and np.isfinite(v).all())
    quaternion_error=float(np.max(np.abs(np.linalg.norm(q[:,3:7],axis=1)-1)))
    upright=1-2*(q[:,4]**2+q[:,5]**2)
    dz=feet[:,0,2]-feet[:,1,2]
    sides=np.where(dz>.015,1,np.where(dz<-.015,-1,0))
    support=sides[sides!=0]
    alternations=int(np.count_nonzero(np.diff(support)))
    distance=float(q[-1,0])
    calculated_pass=bool(n==500 and finite and not row['fell'] and q[:,2].min()>.45 and upright.min()>.7 and distance>=1 and alternations>=6)
    assert clock_error<1e-3,('clock/reset discontinuity',i,clock_error)
    assert quaternion_error<1e-3
    assert abs(distance-row['forward_distance_m'])<1e-4
    assert alternations==row['foot_alternations']
    assert calculated_pass==row['walking_10s_passed']
    result.append({'environment':i,'physical_clock_max_error_s':clock_error,'no_reset_in_first_episode':True,
        'finite':finite,'quaternion_norm_max_error':quaternion_error,'minimum_pelvis_height_m':float(q[:,2].min()),
        'minimum_upright':float(upright.min()),'forward_distance_m':distance,'foot_alternations':alternations,
        'max_foot_height_each_m':feet[:,:,2].max(0).tolist(),'passed':calculated_pass})
summary={'auditor':'retained first-episode raw arrays; independent of reported reward','episodes':result,
    'passed':sum(x['passed'] for x in result),'requested':len(result),
    'criteria':{'duration_s':10,'minimum_distance_m':1,'minimum_foot_alternations':6,'minimum_pelvis_height_m':.45,'minimum_upright':.7}}
(root/f'{a.label}-trajectory-audit.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
