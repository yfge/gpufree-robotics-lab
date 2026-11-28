#!/usr/bin/env python3
import json
from pathlib import Path
import imageio.v2 as imageio
import mujoco
from OpenGL.GL import glGetString, GL_VENDOR, GL_RENDERER, GL_VERSION

root = Path(__file__).resolve().parents[1]
model = mujoco.MjModel.from_xml_string('<mujoco><visual><global offwidth="960" offheight="540"/></visual><worldbody><light pos="0 0 3"/><geom type="plane" size="2 2 .1" rgba=".2 .3 .4 1"/><body pos="0 0 .3"><geom type="box" size=".2 .2 .2" rgba="1 .5 .1 1"/></body></worldbody></mujoco>')
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
renderer = mujoco.Renderer(model, height=540, width=960)
renderer.update_scene(data)
pixels = renderer.render()
report = {name: (glGetString(code) or b"unknown").decode() for name, code in [("vendor", GL_VENDOR), ("renderer", GL_RENDERER), ("version", GL_VERSION)]}
report.update({"shape": list(pixels.shape), "pixel_std": float(pixels.std())})
imageio.imwrite(root / "artifacts/egl-probe.png", pixels)
(root / "artifacts/egl-probe.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
renderer.close()
