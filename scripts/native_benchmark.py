"""G1 passive physics throughput: same model/options, five independent trials.

No policy, reward, observation transfer, reset loop or rendering is timed.
Graph stress is excluded after recorded failures; see docs/failures.md.
Run after all training jobs finish. This is not locomotion-training throughput.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import time
import axinfra as ax
import mujoco
import mujoco_warp.musa_api as mjw
import numpy as np
from native_smoke import load_model

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument("--out",required=True)
p.add_argument("--steps",type=int,default=256)
p.add_argument("--trials",type=int,default=5)
args=p.parse_args()
out=ROOT/args.out;out.mkdir(parents=True,exist_ok=False)
cpu,initial,model_path=load_model("g1")
rows=[]

def cpu_rollout(data, steps):
    for _ in range(steps): mujoco.mj_step(cpu,data)

for worlds in (1,8,32,128):
    workers=min(worlds,16)
    seconds=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for trial in range(args.trials):
            states=[mujoco.MjData(cpu) for _ in range(worlds)]
            for state in states:
                mujoco.mj_resetDataKeyframe(cpu,state,0)
                mujoco.mj_forward(cpu,state)
                state.qacc_warmstart[:]=state.qacc
            list(pool.map(lambda state:cpu_rollout(state,16),states))
            start=time.perf_counter()
            list(pool.map(lambda state:cpu_rollout(state,args.steps),states))
            seconds.append(time.perf_counter()-start)
        finite=all(np.isfinite(state.qpos).all() for state in states)
    row={"backend":"CPU MuJoCo","worlds":worlds,"cpu_threads":workers,
         "seconds":seconds,"median_physics_steps_per_second":worlds*args.steps/statistics.median(seconds),
         "all_worlds_finite":bool(finite)}
    rows.append(row);print(json.dumps(row),flush=True)
    assert finite
    (out/"progress.json").write_text(json.dumps(rows,indent=2))

mjw.init()
with ax.ScopedDevice("musa:0"):
    model=mjw.put_model(cpu)
    model.opt.gpufree_host_early_exit=False
    for mode in ("direct",):
        for worlds in (1,8,32,128,512,2048):
            seconds=[]; preparation=[]
            for trial in range(args.trials):
                prepare_start=time.perf_counter()
                state=mjw.put_data(cpu,initial,nworld=worlds,nconmax=128,njmax=512)
                for _ in range(16): mjw.step(model,state)
                ax.synchronize()
                capture=None
                if mode=="graph":
                    with ax.ScopedCapture() as capture: mjw.step(model,state)
                preparation.append(time.perf_counter()-prepare_start)
                ax.synchronize()
                start=time.perf_counter()
                for _ in range(args.steps):
                    if mode=="graph": ax.capture_launch(capture.graph)
                    else: mjw.step(model,state)
                ax.synchronize()
                seconds.append(time.perf_counter()-start)
                qpos=state.qpos.numpy()
                assert np.isfinite(qpos).all()
            np.savez_compressed(out/f"{mode}-{worlds}-final.npz",qpos=qpos)
            row={"backend":"native MUSA "+mode,"worlds":worlds,"seconds":seconds,
                 "preparation_seconds":preparation,
                 "median_physics_steps_per_second":worlds*args.steps/statistics.median(seconds),
                 "all_worlds_finite":True,"final_total_contacts":int(state.nacon.numpy()[0]),
                 "contact_capacity":state.naconmax,"state_device":str(state.qpos.device)}
            rows.append(row);print(json.dumps(row),flush=True)
            (out/"progress.json").write_text(json.dumps(rows,indent=2))
            del capture

report={"model":str(model_path),"mujoco":mujoco.__version__,"steps_per_trial":args.steps,
        "warmup_steps":16,"trials":args.trials,"timestep":cpu.opt.timestep,
        "solver_iterations":cpu.opt.iterations,"ls_iterations":cpu.opt.ls_iterations,
        "integrator":int(cpu.opt.integrator),"rows":rows,
        "scope":"Passive fixed home control; robot can fall. Physics only, excludes policy/reward/observation/reset/render. CPU and GPU use MuJoCo 3.4.0 and identical G1 options.",
        "concurrency":"Run only after other experiment GPU jobs have exited"}
(out/"result.json").write_text(json.dumps(report,indent=2))
