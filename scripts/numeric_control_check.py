"""Nonzero-control, joint-limit and host-exit equivalence checks."""
import json
from pathlib import Path
import axinfra as ax
import mujoco
import mujoco_warp.musa_api as mjw
import numpy as np
from native_smoke import load_model

root=Path(__file__).resolve().parents[1]
mjw.init()
rows=[]
with ax.ScopedDevice("musa:0"):
    for scene in ("pendulum","g1"):
        cpu,initial,_=load_model(scene)
        rng=np.random.default_rng(31415)
        if scene=="pendulum":
            initial.qpos[:]=[.95,.05]  # force can activate the slider joint limit
            initial.qvel[:]=[.2,-.1]
        else:
            initial.qpos[7:]+=rng.uniform(-.02,.02,cpu.nq-7)
            initial.qvel[:]=rng.uniform(-.02,.02,cpu.nv)
        mujoco.mj_forward(cpu,initial)
        initial.qacc_warmstart[:]=initial.qacc
        model=mjw.put_model(cpu)
        original=mjw.put_data(cpu,initial,nworld=1,nconmax=128,njmax=512)
        early=mjw.put_data(cpu,initial,nworld=1,nconmax=128,njmax=512)
        control_base=initial.ctrl.copy()
        cpu_qpos=[];native_qpos=[];early_qpos=[];errors=[]
        for step in range(64):
            action=control_base+rng.uniform(-.15,.15,cpu.nu)
            if scene=="pendulum":action[:]=.15+np.sin(step*.2)*.2
            initial.ctrl[:]=action
            original.ctrl.assign(np.asarray([action],dtype=np.float32))
            early.ctrl.assign(np.asarray([action],dtype=np.float32))
            mujoco.mj_step(cpu,initial)
            model.opt.gpufree_host_early_exit=False
            mjw.step(model,original)
            model.opt.gpufree_host_early_exit=True
            mjw.step(model,early)
            ax.synchronize()
            a=original.qpos.numpy()[0];b=early.qpos.numpy()[0]
            cpu_qpos.append(initial.qpos.copy());native_qpos.append(a.copy());early_qpos.append(b.copy())
            errors.append(float(np.max(np.abs(a-b))))
            if step==0:
                first_pos=float(np.max(np.abs(a-initial.qpos)))
                first_vel=float(np.max(np.abs(original.qvel.numpy()[0]-initial.qvel)))
                assert np.allclose(a,initial.qpos,atol=5e-4,rtol=5e-4)
                assert np.allclose(original.qvel.numpy()[0],initial.qvel,atol=5e-4,rtol=5e-4)
        np.savez_compressed(root/f"artifacts/nonzero-control-{scene}.npz",cpu_qpos=cpu_qpos,native_qpos=native_qpos,early_qpos=early_qpos)
        row={"scene":scene,"steps":64,"nonzero_controls":True,"first_qpos_error":first_pos,"first_qvel_error":first_vel,
             "host_exit_max_qpos_difference":max(errors),"final_cpu_native_qpos_error":float(np.max(np.abs(a-initial.qpos))),
             "finite":bool(np.isfinite(native_qpos).all()),"last_constraint_count":int(original.nefc.numpy()[0])}
        rows.append(row);print(json.dumps(row),flush=True)
        (root/"artifacts/nonzero-control-check.json").write_text(json.dumps(rows,indent=2))
        assert row["finite"] and row["host_exit_max_qpos_difference"]<5e-5
(root/"artifacts/nonzero-control-check.json").write_text(json.dumps(rows,indent=2))
