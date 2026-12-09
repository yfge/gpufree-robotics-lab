"""Check full reset/forward versus captured reset, including partial world masks."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
import torch_musa
from g1_warp_env import G1WarpEnv

p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--out',required=True);a=p.parse_args()
full=G1WarpEnv(a.model,16,225,graph=True,reset_graph=False)
graph=G1WarpEnv(a.model,16,225,graph=True,reset_graph=True)
full.rng=np.random.default_rng(99);graph.rng=np.random.default_rng(99)
mask=torch.ones(16,device='musa',dtype=torch.bool)
full.reset(mask);graph.reset(mask)
errors=[]
for i in range(40):
    action=torch.full((16,12),.02*np.sin(i*.1),device='musa')
    full.step(action,auto_reset=False);graph.step(action,auto_reset=False)
    q=float((full.qpos-graph.qpos).abs().max().item())
    t=float((full.time-graph.time).abs().max().item())
    errors.append({'control_step':i+1,'qpos_max_error':q,'time_max_error':t})
    assert q<.002 and t<1e-5
    if i%8==7:
        mask.zero_();mask[::3]=True
        full.reset(mask);graph.reset(mask)
        assert float((full.qpos-graph.qpos).abs().max().item())<.002
result={'passed':True,'worlds':16,'steps':40,'partial_resets':5,'qpos_max_error':max(x['qpos_max_error'] for x in errors),'comparisons':errors}
Path(a.out).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
