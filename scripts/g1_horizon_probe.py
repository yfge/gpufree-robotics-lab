"""Measure why an untrained G1 episode ends; never extend it after falling."""
import argparse
import json
from pathlib import Path
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--backend', choices=['cpu','musa'], required=True)
    p.add_argument('--seconds', type=float, default=10)
    p.add_argument('--out', required=True)
    a=p.parse_args()
    out=ROOT/a.out;out.mkdir(parents=True,exist_ok=False)
    rows=[];trajectory=[];started=time.perf_counter()
    if a.backend=='cpu':
        import mujoco
        path=ROOT/'reference/sources/menagerie/unitree_g1/scene_mjx.xml'
        m=mujoco.MjModel.from_xml_path(str(path));d=mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m,d,0)
        dt=m.opt.timestep*5
        for i in range(round(a.seconds/dt)):
            for _ in range(5):mujoco.mj_step(m,d)
            q=d.qpos.copy();trajectory.append(q)
            up=1-2*(q[4]**2+q[5]**2)
            healthy=bool(np.isfinite(q).all() and .45<q[2]<1.3 and up>.3)
            rows.append({'seconds':(i+1)*dt,'x':float(q[0]),'height':float(q[2]),'upright':float(up),'healthy':healthy})
            if not healthy:break
    else:
        import torch
        import torch_musa
        from native_vecenv import NativeMusaVecEnv
        torch.set_num_threads(1)
        env=NativeMusaVecEnv('g1',1)
        env.seed(777);env.reset();dt=env.frame_skip*env.model.opt.timestep
        for i in range(round(a.seconds/dt)):
            _,_,done,info=env.step(np.zeros((1,29),np.float32))
            q=info[0]['terminal_qpos'] if done[0] else env.qpos[0].cpu().numpy().copy()
            trajectory.append(q);up=1-2*(q[4]**2+q[5]**2)
            rows.append({'seconds':(i+1)*dt,'x':float(q[0]),'height':float(q[2]),'upright':float(up),'healthy':bool(not done[0])})
            if done[0]:break
        env.close()
    np.savez_compressed(out/'trajectory.npz',qpos=trajectory)
    result={'backend':a.backend,'controller':'fixed home position targets; no trained policy',
            'requested_seconds':a.seconds,'completed_seconds':rows[-1]['seconds'],
            'walking_learned':False,'terminated':not rows[-1]['healthy'],
            'wall_seconds':time.perf_counter()-started,'samples':rows}
    (out/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='samples'}),flush=True)

if __name__=='__main__':main()
