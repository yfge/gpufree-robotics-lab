"""Check direct dispatch versus graph capture from identical initial states."""
import json
import argparse
from pathlib import Path
import axinfra as ax
import mujoco_warp.musa_api as mjw
import numpy as np
from native_smoke import load_model

root = Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument("--scene",choices=["pendulum","g1"],default="g1")
args=p.parse_args()
mjw.init()
rows = []
with ax.ScopedDevice("musa:0"):
    for scene in (args.scene,):
        cpu, initial, _ = load_model(scene)
        model = mjw.put_model(cpu)
        direct = mjw.put_data(cpu, initial, nworld=8, nconmax=128, njmax=512)
        captured = mjw.put_data(cpu, initial, nworld=8, nconmax=128, njmax=512)
        mjw.step(model, direct)
        mjw.step(model, captured)
        ax.synchronize()
        # put_data clears the vendor temporary-array cache. Warm these exact
        # data objects; allocating another state here would invalidate warmup.
        print("GPUFree capturing one step: "+scene,flush=True)
        with ax.ScopedCapture() as capture:
            for _ in range(1):
                mjw.step(model, captured)
        for _ in range(20):
            for _ in range(1): mjw.step(model, direct)
            ax.capture_launch(capture.graph)
        ax.synchronize()
        a, b = direct.qpos.numpy(), captured.qpos.numpy()
        row = {"scene":scene,"worlds":8,"steps":21,
               "qpos_max_abs_difference":float(np.max(np.abs(a-b))),
               "qpos_allclose":bool(np.allclose(a,b,atol=5e-5,rtol=5e-5)),
               "all_finite":bool(np.isfinite(b).all()),
               "native_contacts":int(captured.nacon.numpy()[0])}
        rows.append(row)
        print(json.dumps(row),flush=True)
        assert row["qpos_allclose"] and row["all_finite"]
(root/f"artifacts/native-graph-check-{args.scene}.json").write_text(json.dumps(rows,indent=2))
