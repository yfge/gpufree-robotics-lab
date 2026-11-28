#!/usr/bin/env python3
"""Prove native MUSA simulation ownership and compare the first CPU step."""
import argparse
import json
import os
from pathlib import Path
import time
import axinfra as ax
import gymnasium as gym
import mujoco
import mujoco_warp.musa_api as mjw
import numpy as np
import torch
import torch_musa

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = Path(os.environ.get("GPUFREE_REFERENCE_LAB", str(ROOT / "reference")))


def load_model(name):
    if name == "g1":
        path = REFERENCE / "sources/menagerie/unitree_g1/scene_mjx.xml"
    elif name == "humanoid":
        path = ROOT / "sources/mujoco_warp_musa_c/benchmark/humanoid/humanoid.xml"
    elif name == "pendulum":
        path = Path(gym.__file__).parent / "envs/mujoco/assets/inverted_pendulum.xml"
    else:
        raise ValueError(name)
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    if model.nkey:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    data.qacc_warmstart[:] = data.qacc
    return model, data, path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", choices=["g1", "humanoid", "pendulum"], default="g1")
    p.add_argument("--worlds", type=int, default=1)
    p.add_argument("--steps", type=int, default=256)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    assert torch.musa.is_available()
    mjw.init()
    with ax.ScopedDevice("musa:0"):
        model, cpu, path = load_model(a.scene)
        m = mjw.put_model(model)
        d = mjw.put_data(model, cpu, nworld=a.worlds, nconmax=128, njmax=512)
        view = ax.to_torch(d.qpos)
        assert view.device.type == "musa"
        assert view.data_ptr() == d.qpos.ptr
        trajectory, contacts = [], []
        start = time.perf_counter()
        for i in range(a.steps):
            mujoco.mj_step(model, cpu)
            mjw.step(m, d)
            ax.synchronize()
            qpos = d.qpos.numpy()[0]
            qvel = d.qvel.numpy()[0]
            if i == 0:
                first = {"qpos_max_abs_error": float(np.max(np.abs(qpos - cpu.qpos))),
                         "qvel_max_abs_error": float(np.max(np.abs(qvel - cpu.qvel))),
                         "atol": 0.0005, "rtol": 0.0005,
                         "qpos_allclose": bool(np.allclose(qpos, cpu.qpos, atol=0.0005, rtol=0.0005)),
                         "qvel_allclose": bool(np.allclose(qvel, cpu.qvel, atol=0.0005, rtol=0.0005))}
            trajectory.append(qpos)
            contacts.append(int(d.nacon.numpy()[0]))
        elapsed = time.perf_counter() - start
        trajectory = np.asarray(trajectory)
        np.savez_compressed(out / "trajectory.npz", qpos=trajectory, cpu_final_qpos=cpu.qpos.copy(), contacts=contacts)
        report = {"scene": a.scene, "model_path": str(path), "mujoco": mujoco.__version__,
                  "worlds": a.worlds, "steps": a.steps, "sim_seconds": a.steps * model.opt.timestep,
                  "physics": "MooreThreads native C++/MUSA kernels via mujoco_warp.musa_api",
                  "state_device": str(d.qpos.device), "torch_view_device": str(view.device),
                  "zero_copy_pointer_equal": view.data_ptr() == d.qpos.ptr,
                  "state_shape": list(d.qpos.shape), "nq": model.nq, "nv": model.nv, "nu": model.nu,
                  "all_worlds_finite": bool(torch.isfinite(view).all().item()),
                  "first_step_cpu_comparison": first, "finite": bool(np.isfinite(trajectory).all()),
                  "max_total_contacts": max(contacts), "last_total_contacts": contacts[-1],
                  "multi_step_qpos_max_abs_error": float(np.max(np.abs(trajectory[-1] - cpu.qpos))),
                  "wall_seconds_including_cpu_reference_and_copies": elapsed,
                  "gait_training": False}
        (out / "result.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)
        assert report["finite"] and report["all_worlds_finite"] and first["qpos_allclose"] and first["qvel_allclose"]


if __name__ == "__main__":
    main()
