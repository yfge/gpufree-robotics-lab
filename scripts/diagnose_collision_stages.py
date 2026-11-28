"""Localize upstream failures without changing collision kernels or tolerances."""
import json
from pathlib import Path
import axinfra as ax
import mujoco
import mujoco_warp.musa_api as mjw
from mujoco_warp._src.mujoco_musa import collision_driver as cd
from mujoco_warp._src.mujoco_musa.tests import musa_test_data
from mujoco_warp._src.mujoco_musa.tests.collision_driver_test import CollisionTest
import numpy as np

mjw.init()
rows = []
with ax.ScopedDevice("musa:0"):
    for name in ("box_box_ee", "box_box_ee_deep"):
        cpu, cdata, model, data = musa_test_data.fixture(xml=CollisionTest._FIXTURES[name])
        cd.collision(model, data)
        ax.synchronize()
        row = {"fixture": name, "cpu_contacts": int(cdata.ncon),
               "broadphase": str(model.opt.broadphase), "filter": int(model.opt.broadphase_filter),
               "native_candidates": int(data.ncollision.numpy()[0]),
               "native_contacts": int(data.nacon.numpy()[0]),
               "geom_xpos_max_abs_error": float(np.max(np.abs(data.geom_xpos.numpy()[0]-cdata.geom_xpos))),
               "geom_xmat_max_abs_error": float(np.max(np.abs(data.geom_xmat.numpy()[0].reshape(-1,9)-cdata.geom_xmat)))}
        if row["native_candidates"]:
            row["candidate_pairs"] = data.collision_pair.numpy()[:row["native_candidates"]].tolist()
        rows.append(row)
out = Path(__file__).resolve().parents[1]/"artifacts/collision-stage-diagnosis.json"
out.write_text(json.dumps(rows, indent=2))
print(json.dumps(rows, indent=2))
