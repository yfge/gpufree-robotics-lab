"""One configuration per process, using the proven training context lifecycle."""
import argparse,hashlib,json,statistics,time
from pathlib import Path
import axinfra as ax
import mujoco_warp.musa_api as mjw
import numpy as np
import torch
from native_vecenv import NativeMusaVecEnv

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--worlds',type=int,required=True)
p.add_argument('--mode',choices=['direct','graph'],required=True)
p.add_argument('--steps',type=int,default=256);p.add_argument('--trials',type=int,default=5)
p.add_argument('--out',required=True);args=p.parse_args()
out=ROOT/args.out;assert not out.exists(),str(out);out.parent.mkdir(parents=True,exist_ok=True)
start_setup=time.perf_counter()
env=NativeMusaVecEnv('g1',args.worlds,use_graph=args.mode=='graph')
setup=time.perf_counter()-start_setup
seconds=[];hashes=[];deltas=[];first=None
for trial in range(args.trials):
    print(json.dumps({'worlds':args.worlds,'trial':trial,'stage':'reset'}),flush=True)
    env.reset_selected(np.ones(args.worlds,dtype=bool))
    env.qpos.copy_(env.home.expand_as(env.qpos));env.qvel.zero_();env.ctrl.copy_(env.home_ctrl.expand_as(env.ctrl))
    torch.musa.synchronize()
    with ax.ScopedDevice('musa:0'):
        # After capture, keep replaying the graph. Direct step() can replace
        # the vendor's global scratch buffers referenced by the captured graph.
        for _ in range(16):
            if env.graph is None:mjw.step(env.m,env.d)
            else:ax.capture_launch(env.graph)
    ax.synchronize()
    start=time.perf_counter()
    with ax.ScopedDevice('musa:0'):
        for _ in range(args.steps):
            if env.graph is None:mjw.step(env.m,env.d)
            else:ax.capture_launch(env.graph)
    ax.synchronize()
    seconds.append(time.perf_counter()-start)
    qpos=env.qpos.cpu().numpy().copy()
    assert np.isfinite(qpos).all()
    if first is None:first=qpos.copy()
    deltas.append(float(np.max(np.abs(qpos-first))))
    hashes.append(hashlib.sha256(qpos.tobytes()).hexdigest())
    print(json.dumps({'worlds':args.worlds,'mode':args.mode,'trial':trial,'seconds':seconds[-1],'repeat_qpos_max_difference':deltas[-1]}),flush=True)
row={'backend':'native MUSA '+args.mode,'worlds':args.worlds,'seconds':seconds,
     'setup_seconds':setup,'median_physics_steps_per_second':args.worlds*args.steps/statistics.median(seconds),
     'all_worlds_finite':True,'contact_capacity':env.d.naconmax,'state_device':str(env.d.qpos.device),
     'lifecycle':'Independent process; NativeMusaVecEnv owns contexts, graph and reset; Torch copies outside AX scopes',
     'trial_qpos_sha256':hashes,'repeat_qpos_max_differences':deltas,'steps_per_trial':args.steps,'trials':args.trials}
np.savez_compressed(out.with_suffix('.npz'),qpos=qpos)
out.write_text(json.dumps(row,indent=2));print(json.dumps(row),flush=True)
env.close()
