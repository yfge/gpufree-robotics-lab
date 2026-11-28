"""CPU-only standing diagnostic; fixed targets are not a learned walking policy."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import itertools
import json
from pathlib import Path
import shutil
import time
import mujoco
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);args=p.parse_args()
    out=ROOT/args.out;out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,out/'code.py')
    model=mujoco.MjModel.from_xml_path(str(ROOT/'reference/sources/menagerie/unitree_g1/scene_mjx.xml'))
    cases=list(itertools.product(['stock','unitree12'],[-.04,-.02,0,.02,.04],[0,.02]))
    def evaluate(item):
        index,(gains,ankle,hip)=item;m=copy.copy(model)
        if gains=='unitree12':
            kp=np.array([100,100,100,150,40,40]*2)
            kd=np.array([2,2,2,4,2,2]*2)
            m.actuator_gainprm[:12,0]=kp;m.actuator_biasprm[:12,1]=-kp
            for i in range(12):m.dof_damping[m.jnt_dofadr[m.actuator_trnid[i,0]]]=kd[i]
        d=mujoco.MjData(m);mujoco.mj_resetDataKeyframe(m,d,0)
        d.ctrl[[4,10]]+=ankle;d.ctrl[[0,6]]+=hip
        qpos=[];started=time.perf_counter();healthy=True
        for step in range(round(10/(5*m.opt.timestep))):
            mujoco.mj_step(m,d,nstep=5);q=d.qpos.copy();qpos.append(q)
            up=1-2*(q[4]**2+q[5]**2)
            healthy=bool(np.isfinite(q).all() and .45<q[2]<1.3 and up>.7)
            if not healthy:break
        np.savez_compressed(out/f'case-{index:02d}.npz',qpos=qpos,ctrl=d.ctrl.copy())
        return {'case':index,'gains':gains,'ankle_pitch_bias':ankle,'hip_pitch_bias':hip,
                'seconds':len(qpos)*5*m.opt.timestep,'healthy_at_end':healthy,
                'final_x':float(d.qpos[0]),'final_height':float(d.qpos[2]),'final_upright':float(up),
                'wall_seconds':time.perf_counter()-started,'controller':'constant joint position targets',
                'physics':'CPU MuJoCo','learned_walking':False}
    with ThreadPoolExecutor(max_workers=8) as pool:rows=list(pool.map(evaluate,enumerate(cases)))
    (out/'result.json').write_text(json.dumps({'purpose':'Standing/control conditioning, not learning or walking acceptance',
                                              'mujoco':mujoco.__version__,'rows':rows},indent=2))
    print(json.dumps(sorted(rows,key=lambda r:(r['seconds'],r['final_upright']),reverse=True)[:8],indent=2))

if __name__=='__main__':main()
