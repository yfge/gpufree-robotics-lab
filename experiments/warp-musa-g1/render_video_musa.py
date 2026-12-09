"""Render recorded states with the pinned Warp-MUSA ray tracer; no integration."""
from pathlib import Path
import argparse, hashlib, json, subprocess
import numpy as np
import mujoco
import mujoco_warp as mjw
import warp as wp

p = argparse.ArgumentParser()
p.add_argument('--run', required=True)
p.add_argument('--model', required=True)
p.add_argument('--label', choices=['before', 'after', 'reloaded'], required=True)
p.add_argument('--width', type=int, default=640)
p.add_argument('--height', type=int, default=360)
a = p.parse_args()
run = Path(a.run).resolve()
source = run / f'{a.label}-trajectories.npz'
rows = json.loads((run / f'{a.label}-evaluation.json').read_text())
row = next(x for x in rows if x['environment'] == 0)
states = np.load(source)
poses = states['qpos'][:row['steps'], 0]
velocities = states['qvel'][:row['steps'], 0]
target = run / f'{a.label}-musa.mp4'
assert not target.exists(), 'Preserve existing evidence videos'
stride = 1 if len(poses) % 2 else 2
fps = 50 // stride
wp.init()
wp.set_device('musa:0')
cm = mujoco.MjModel.from_xml_path(a.model)
cd = mujoco.MjData(cm)
cd.qpos[:] = poses[0]
cd.qvel[:] = velocities[0]
mujoco.mj_forward(cm, cd)
m = mjw.put_model(cm)
d = mjw.put_data(cm, cd, nworld=1, nconmax=128, njmax=512)
rc = mjw.create_render_context(cm, nworld=1, cam_res=(a.width, a.height),
                               render_rgb=True, render_depth=False)

def forward_render():
    mjw.forward(m, d)
    mjw.refit_bvh(m, d, rc)
    mjw.render(m, d, rc)

forward_render()
wp.synchronize()
with wp.ScopedCapture(device='musa:0') as capture:
    forward_render()
wp.synchronize()
print('RGB SHAPE', rc.rgb_data.shape, flush=True)
overlay_file = run / f'{a.label}-musa-overlay.txt'
overlay_file.write_text(f'GPUFree S4000 | Warp-MUSA | {run.name}\n'
                        f'{a.label} | env 0 | {len(poses)*.02:.2f}s | 1x | '
                        f'pass {sum(x["walking_10s_passed"] for x in rows)}/{len(rows)}')
overlay = ('drawbox=x=0:y=0:w=iw:h=54:color=black@0.65:t=fill,'
           f'drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:'
           f'textfile={overlay_file}:fontcolor=white:fontsize=13:x=10:y=10')
cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo',
       '-vcodec', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{a.width}x{a.height}',
       '-r', str(fps), '-i', '-', '-vf', overlay, '-an', '-c:v', 'libx264',
       '-pix_fmt', 'yuv420p', '-crf', '22', '-movflags', '+faststart', str(target)]
process = subprocess.Popen(cmd, stdin=subprocess.PIPE)
try:
    for i in range(0, len(poses), stride):
        wp.copy(d.qpos, wp.array(poses[i:i+1].astype(np.float32), device='musa:0'))
        wp.copy(d.qvel, wp.array(velocities[i:i+1].astype(np.float32), device='musa:0'))
        wp.capture_launch(capture.graph)
        wp.synchronize()
        packed = rc.rgb_data.numpy().reshape(-1)
        assert packed.size == a.width*a.height, packed.shape
        rgb = np.stack([(packed >> 16) & 255, (packed >> 8) & 255, packed & 255], -1)
        rgb = rgb.astype(np.uint8).reshape(a.height, a.width, 3)
        if i == 0:
            from PIL import Image
            Image.fromarray(rgb).save(run / f'{a.label}-musa-first-frame.png')
        process.stdin.write(rgb.tobytes())
finally:
    process.stdin.close()
assert process.wait() == 0
metadata = {'video': target.name, 'sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
            'trajectory': source.name, 'trajectory_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'environment': 0, 'fps': fps, 'frames': len(poses[::stride]),
            'actual_seconds': len(poses[::stride])/fps,
            'physics': 'MooreThreads/mujoco_warp_musa on GPUFree MTT S4000',
            'rendering': 'Warp-MUSA GPU forward kinematics and ray tracing from recorded states; CPU ffmpeg encoding; no mj_step integration',
            'warp_version': wp.__version__, 'mujoco_version': mujoco.__version__,
            'evaluation': row, 'all_episodes_passed': sum(x['walking_10s_passed'] for x in rows)}
(run / f'{a.label}-musa-video.json').write_text(json.dumps(metadata, indent=2)+'\n')
print(json.dumps(metadata, indent=2), flush=True)
