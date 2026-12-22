"""基于实际逐帧轨迹独立核对姿态和步态。"""

from pathlib import Path
import numpy as np
import mujoco as mj
import os
import json
import sys

ROOT = Path(__file__).resolve().parents[1]


def write(path, o):
    t = path.with_suffix(".tmp")
    t.write_text(json.dumps(o, ensure_ascii=False, indent=1, allow_nan=False) + "\n")
    t.replace(path)


def measure(p, name):
    p = Path(p)
    m = mj.MjModel.from_xml_path(os.environ["MODEL"])
    d = mj.MjData(m)
    torso = m.body("torso_link").id
    r = json.loads((p / "reloaded-evaluation.json").read_text())
    a = np.load(p / "reloaded-trajectories.npz")
    qpos = a["qpos"]
    foot = a["feet"]
    ctrl = a["ctrl"]
    qvel = a["qvel"]
    clock = a["time"]
    stats = []
    for i, e in enumerate(r):
        n = e["steps"]
        q = qpos[:n, i]
        f = foot[:n, i]
        assert (
            e["environment"] == i
            and np.isfinite(q).all()
            and np.max(abs(clock[:n, i] - np.arange(1, n + 1) * 0.02)) < 0.001
        )
        rot = []
        for x in q:
            d.qpos[:] = x
            mj.mj_kinematics(m, d)
            rot.append(d.xmat[torso].copy().reshape(3, 3))
        rot = np.asarray(rot)
        pitch = np.degrees(np.arcsin(np.clip(rot[:, 2, 0], -1, 1)))
        roll = np.degrees(np.arctan2(rot[:, 2, 1], rot[:, 2, 2]))
        yaw = np.degrees(np.arctan2(rot[:, 1, 0], rot[:, 0, 0]))
        upright = 1 - 2 * (q[:, 4] ** 2 + q[:, 5] ** 2)
        dz = f[:, 0, 2] - f[:, 1, 2]
        alt = int(np.count_nonzero(np.diff(np.sign(dz[abs(dz) > 0.015]))))
        passed = bool(
            n == 500
            and not e["fell"]
            and q[:, 2].min() > 0.45
            and upright.min() > 0.7
            and q[-1, 0] >= 1
            and alt >= 6
        )
        assert (
            alt == e["foot_alternations"]
            and passed == e["walking_10s_passed"]
            and abs(q[-1, 0] - e["forward_distance_m"]) < 0.0001
        )
        vfeet = np.linalg.norm(np.diff(f[:, :, :2], axis=0), axis=2) / 0.02
        stance = (f[:-1, :, 2] < 0.01) & (f[1:, :, 2] < 0.01)
        lateral_local = np.abs(
            np.diff(f[:, :, 1], axis=1)[:, 0] * np.cos(np.radians(yaw))
            - np.diff(f[:, :, 0], axis=1)[:, 0] * np.sin(np.radians(yaw))
        )
        row = dict(
            lean=np.maximum(pitch, 0).mean(),
            forward_lean=np.maximum(-pitch, 0).mean(),
            pitch_abs=abs(pitch).mean(),
            lean_p95=np.percentile(pitch, 95),
            roll=abs(roll).mean(),
            yaw=abs(yaw).mean(),
            distance=q[-1, 0],
            drift=abs(q[-1, 1]),
            tilt=np.degrees(np.arccos(np.clip(rot[:, 2, 2], -1, 1))).mean(),
            foot_gap=lateral_local.mean(),
            foot_slide=vfeet[stance].mean() if stance.any() else 0,
            velocity_change=np.abs(np.diff(qvel[:n, i, 6:18], axis=0)).mean() if n > 1 else 0,
            action_change=np.abs(np.diff(ctrl[:n, i, :12], axis=0)).mean() if n > 1 else 0,
        )
        stats.append(dict({k: float(v) for k, v in row.items()}, steps=n, alternations=alt, passed=passed))
    summary = {k: float(np.mean([s[k] for s in stats])) for k in stats[0]}
    summary.update(
        name=name,
        path=os.path.relpath((p / "reloaded-trajectories.npz").resolve(), ROOT),
        steps=r[0]["steps"],
        passed=sum(s["passed"] for s in stats),
        total=len(r),
    )
    write(p / "metrics.json", {"summary": summary, "rows": stats})
    print(json.dumps(summary), flush=True)
    return summary


if __name__ == "__main__":
    measure(*sys.argv[1:])
