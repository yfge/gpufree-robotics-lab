import json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
rows=[]
for scene in ('pendulum','g1'):
 z=np.load(root/f'artifacts/nonzero-control-{scene}.npz')
 delta=np.abs(z['native_qpos']-z['early_qpos'])
 errors=np.max(np.abs(z['native_qpos']-z['cpu_qpos']),axis=1)
 rows.append({'scene':scene,'steps':len(errors),'nonzero_controls':True,'first_qpos_error':float(errors[0]),'max_cpu_native_qpos_error':float(errors.max()),'final_cpu_native_qpos_error':float(errors[-1]),'host_exit_max_qpos_difference':float(delta.max()),'host_exit_allclose_at_5e_5':bool(delta.max()<5e-5),'host_exit_enabled_in_training':scene=='pendulum','source_npz':f'nonzero-control-{scene}.npz'})
(root/'artifacts/nonzero-control-summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2))
