from pathlib import Path
import os,json,numpy as np,torch,torch_musa
import mujoco,mujoco_warp as mjw,warp as wp
from g1_warp_env import G1WarpEnv
from g1_scratch_recipe import task_reward
b=Path(os.environ.get('GPUFREE_BACKEND_ROOT','/root/gpufree-data/mujoco-warp-s4000-20261208T102100Z'));env=G1WarpEnv(b/'models/unitree_g1/scene_mjx.xml',4,recipe='legged12-v7',graph=True,reset_graph=True)
yaws=np.array([0,np.pi/2,-np.pi/2,np.pi]);q=env.qpos.cpu().numpy().copy();q[:,3:7]=0;q[:,3]=np.cos(yaws/2);q[:,6]=np.sin(yaws/2);v=np.zeros((4,35),np.float32);v[:,0]=.4
env.qpos.copy_(torch.tensor(q,device='musa'));env.qvel.copy_(torch.tensor(v,device='musa'));torch.musa.synchronize();mjw.forward(env.m,env.d);wp.synchronize();obs=env.observe().cpu().numpy();heading=np.stack([np.sin(yaws),np.cos(yaws)-1],axis=1);err=float(np.abs(obs[:,10:12]-heading).max());assert err<1e-6
args=[env.qpos,env.qvel,env.sensordata[:,env.linadr:env.linadr+3],env.sensordata[:,env.gyroadr:env.gyroadr+3],env.site_xpos[:,env.feet,:],env.phase,env.home,.4,torch.ones(4,device='musa',dtype=torch.bool)]
fv=torch.zeros((4,2,3),device='musa');air=torch.zeros((4,2),device='musa');gpu=task_reward(*args,torch,'legged12-v7',fv,air).cpu().numpy();cpuargs=[x.cpu().numpy() if torch.is_tensor(x) else x for x in args];cpu=task_reward(*cpuargs,np,'legged12-v7',fv.cpu().numpy(),air.cpu().numpy());reward_err=float(np.abs(gpu-cpu).max());assert reward_err<1e-5
cd=mujoco.MjData(env.cpu_model);cd.qpos[:]=q[1];cd.qvel[:]=v[1];mujoco.mj_forward(env.cpu_model,cd);local=cd.sensordata[env.linadr:env.linadr+3];assert abs(local[0])<1e-5 and abs(local[1]+.4)<1e-5
r={'passed':True,'scope':'Synthetic rotated states and CPU reference kinematics, no PPO success claim','yaw_radians':yaws.tolist(),'observation_heading_max_error':err,'reward_cpu_gpu_max_error':reward_err,'gpu_rewards':gpu.tolist(),'world_velocity_input':[.4,0,0],'yaw_pi_over_2_cpu_local_velocity':local.tolist(),'observation_device':'musa:0'}
Path('heading-and-world-velocity-check.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r),flush=True)
