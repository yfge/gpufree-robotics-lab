#!/usr/bin/env python3
"""True PPO training with native MUSA physics and a MUSA policy."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import shutil
import axinfra as ax
import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
import torch_musa
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.evaluation import evaluate_policy
from native_vecenv import NativeMusaVecEnv

ROOT = Path(__file__).resolve().parents[1]


def digest(policy):
    return hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in policy.parameters())).hexdigest()


class Metrics(BaseCallback):
    def __init__(self, out):
        super().__init__(); self.out = out; self.start = time.perf_counter()

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        episodes = list(self.model.ep_info_buffer)
        row = {"steps":self.num_timesteps,"elapsed_seconds":time.perf_counter()-self.start,
               "mean_episode_return":float(np.mean([e["r"] for e in episodes])) if episodes else None,
               "mean_episode_length":float(np.mean([e["l"] for e in episodes])) if episodes else None,
               "optimization_epochs":self.model._n_updates,
               "policy_device":str(self.model.device),"physics":"native MUSA",
               "musa_allocated_bytes":torch.musa.memory_allocated(),
               **{k:float(v) for k,v in self.model.logger.name_to_value.items() if k.startswith("train/") and np.isscalar(v)}}
        with (self.out / "metrics.jsonl").open("a") as f: f.write(json.dumps(row)+"\n")
        (self.out / "progress.json").write_text(json.dumps(row,indent=2))
        self.model.save(self.out / "latest-policy")
        from dashboard import build
        build()
        print(json.dumps(row),flush=True)


def record(model, env, out, label):
    env.seed(777)
    obs = env.reset()
    mjd = mujoco.MjData(env.model)
    env.model.vis.global_.offwidth = 960
    env.model.vis.global_.offheight = 540
    env.model.vis.quality.shadowsize = 1024
    renderer = mujoco.Renderer(env.model, height=540, width=960)
    camera = mujoco.MjvCamera()
    if env.task == "g1":
        camera.distance=2.6; camera.azimuth=135; camera.elevation=-14; camera.lookat[:]=[0,0,.7]
    else:
        mujoco.mjv_defaultFreeCamera(env.model, camera)
    control_dt = env.frame_skip * env.model.opt.timestep
    stride = max(1,round(1/(25*control_dt)))
    fps = 1/(stride*control_dt)
    poses = []
    score = 0
    with imageio.get_writer(out/f"{label}.mp4",fps=fps,codec="libx264",macro_block_size=2) as writer:
        for index in range(max(1,round(8/control_dt))):
            actions,_ = model.predict(obs,deterministic=True)
            obs,rewards,done,infos = env.step(actions)
            qpos = infos[0]["terminal_qpos"] if done[0] else env.qpos[0].cpu().numpy().copy()
            poses.append(qpos)
            score += float(rewards[0])
            if index % stride == 0:
                mjd.qpos[:] = qpos
                mujoco.mj_forward(env.model,mjd)  # CPU render preparation, including forward computation; no CPU integration
                renderer.update_scene(mjd,camera=camera)
                writer.append_data(renderer.render())
            if done[0]: break
    renderer.close()
    np.savez_compressed(out/f"{label}-trajectory.npz",qpos=poses)
    return {"return":score,"control_steps":len(poses),"sim_seconds":len(poses)*control_dt,"video_fps":fps,"seed":777}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--task",choices=["pendulum","g1"],default="pendulum")
    p.add_argument("--steps",type=int,default=131072)
    p.add_argument("--worlds",type=int,default=16)
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--out",required=True)
    p.add_argument("--graph",action="store_true",help="Use a verified one-physics-step MUSA graph")
    p.add_argument("--host-early-stop",action="store_true",help="Pendulum direct mode only: stop after native convergence")
    a=p.parse_args()
    out=ROOT/a.out; out.mkdir(parents=True,exist_ok=False)
    (out/"code").mkdir()
    for file in ("native_train.py","native_vecenv.py","native_smoke.py"):
        shutil.copy2(ROOT/"scripts"/file,out/"code"/file)
    (out/"arguments.json").write_text(json.dumps(vars(a),indent=2))
    torch.set_num_threads(1)
    env=NativeMusaVecEnv(a.task,a.worlds,use_graph=a.graph,host_early_stop=a.host_early_stop)
    cpu_step_calls = 0
    original_cpu_step = mujoco.mj_step
    def audit_cpu_step(*args,**kwargs):
        nonlocal cpu_step_calls
        cpu_step_calls += 1
        return original_cpu_step(*args,**kwargs)
    mujoco.mj_step = audit_cpu_step
    model=PPO("MlpPolicy",env,device="musa",n_steps=128,batch_size=256,n_epochs=a.epochs,seed=a.seed,
              learning_rate=0.0003,verbose=0,tensorboard_log=str(out/"tensorboard"))
    assert all(p.device.type=="musa" for p in model.policy.parameters())
    before=digest(model.policy)
    env.seed(20261128); env.reset()
    baseline=evaluate_policy(model,env,n_eval_episodes=10,deterministic=True,return_episode_rewards=True,warn=False)
    baseline=([float(x) for x in baseline[0]],[int(x) for x in baseline[1]])
    (out/"baseline.json").write_text(json.dumps({"returns":baseline[0],"lengths":baseline[1]},indent=2))
    before_video=record(model,env,out,"before")
    env.clear_profile()
    env.seed(a.seed)
    start=time.perf_counter()
    model.learn(a.steps,callback=Metrics(out),tb_log_name="native-musa-ppo")
    torch.musa.synchronize(); ax.synchronize(); elapsed=time.perf_counter()-start
    training_profile = dict(env.profile)
    after=digest(model.policy)
    env.seed(20261128); env.reset()
    trained=evaluate_policy(model,env,n_eval_episodes=10,deterministic=True,return_episode_rewards=True,warn=False)
    trained=([float(x) for x in trained[0]],[int(x) for x in trained[1]])
    model.save(out/"policy")
    after_video=record(model,env,out,"after")
    summary={"task":a.task,"seed":a.seed,"pretrained_weights":False,"timesteps":model.num_timesteps,
             "worlds":a.worlds,"physics":"native MUSA MuJoCo kernels","policy_device":str(model.device),
             "physics_state_devices":[str(env.d.qpos.device),str(env.d.qvel.device),str(env.d.ctrl.device)],
             "zero_copy_state_pointer_equal":env.qpos.data_ptr()==env.d.qpos.ptr,
             "host_work":"Python scheduling, NumPy VecEnv observation/action boundary, evaluation and CPU Mesa rendering",
             "cpu_dynamics_integration":False,"mujoco":mujoco.__version__,
             "audited_cpu_mj_step_calls":cpu_step_calls,"graph_capture":a.graph,
             "host_early_stop":a.host_early_stop,
             "environment_wall_profile":training_profile,
             "profile_note":"Wall-clock stages include Python dispatch and synchronization; these are not pure GPU kernel timings",
             "wall_seconds":elapsed,"training_transitions_per_second":model.num_timesteps/elapsed,
             "optimization_epochs":model._n_updates,
             "adam_step_counters":sorted({int(s["step"].item()) for s in model.policy.optimizer.state.values()}),
             "before_sha256":before,"after_sha256":after,"parameters_changed":before!=after,
             "parameter_devices":sorted({str(p.device) for p in model.policy.parameters()}),
             "gradient_devices":sorted({str(p.grad.device) for p in model.policy.parameters() if p.grad is not None}),
             "baseline_returns":baseline[0],"baseline_lengths":baseline[1],
             "trained_returns":trained[0],"trained_lengths":trained[1],
             "evaluation_seed":20261128,"evaluation_episodes":10,
             "before_video":before_video,"after_video":after_video,
             "g1_walking_learned":False if a.task=="g1" else None}
    (out/"result.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)
    assert summary["parameters_changed"]
    from dashboard import build
    build()
    env.close()


if __name__=="__main__": main()
