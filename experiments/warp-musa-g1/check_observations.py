"""Compare moving-state MUSA observations with independent CPU forward kinematics."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
import torch_musa
import mujoco
import mujoco_warp as mjw
import warp as wp
from g1_warp_env import G1WarpEnv

p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--out',required=True);a=p.parse_args()
env=G1WarpEnv(a.model,4,225,graph=True,reset_graph=True)
cpu=mujoco.MjData(env.cpu_model);rows=[]
for step in range(20):
    action=torch.zeros((4,12),device='musa');action[:,[0,6]]=.1
    env.step(action,auto_reset=False)
    # Recompute at the exact saved integration state, removing the normal one-substep sensor lag.
    torch.musa.synchronize();mjw.forward(env.m,env.d);wp.synchronize()
    cpu.qpos[:]=env.qpos[0].cpu().numpy();cpu.qvel[:]=env.qvel[0].cpu().numpy();cpu.ctrl[:]=env.ctrl[0].cpu().numpy()
    mujoco.mj_forward(env.cpu_model,cpu)
    gpu=env.sensordata[0].cpu().numpy()
    velocity_error=float(np.abs(gpu[env.linadr:env.linadr+3]-cpu.sensordata[env.linadr:env.linadr+3]).max())
    gyro_error=float(np.abs(gpu[env.gyroadr:env.gyroadr+3]-cpu.sensordata[env.gyroadr:env.gyroadr+3]).max())
    gravity_error=float(np.abs(env.site_xmat[0,env.imu,2,:].cpu().numpy()-cpu.site_xmat[env.imu].reshape(3,3)[2]).max())
    rows.append({'step':step+1,'velocity_error':velocity_error,'gyro_error':gyro_error,'gravity_error':gravity_error,
        'gpu_velocity':gpu[env.linadr:env.linadr+3].tolist(),'cpu_velocity':cpu.sensordata[env.linadr:env.linadr+3].tolist()})
    assert velocity_error<.005 and gyro_error<.005 and gravity_error<.001
result={'passed':True,'steps':20,'max_velocity_error':max(x['velocity_error'] for x in rows),
    'max_gyro_error':max(x['gyro_error'] for x in rows),'max_gravity_error':max(x['gravity_error'] for x in rows),'rows':rows}
Path(a.out).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
