"""Render saved GPU states on the local CPU; never integrate another trajectory."""
from pathlib import Path
import argparse,hashlib,json,subprocess
import numpy as np
import mujoco

p=argparse.ArgumentParser()
p.add_argument('--run',required=True);p.add_argument('--model',required=True)
p.add_argument('--label',choices=['before','after','reloaded'],required=True)
a=p.parse_args();run=Path(a.run).resolve()
source=run/f'{a.label}-trajectories.npz';evaluation=run/f'{a.label}-evaluation.json'
rows=json.loads(evaluation.read_text());row=next(x for x in rows if x['environment']==0)
poses=np.load(source)['qpos'][:row['steps'],0]
target=run/f'{a.label}.mp4'
assert not target.exists(),'Preserve existing evidence videos'
stride=1 if len(poses)%2 else 2
fps=50//stride
m=mujoco.MjModel.from_xml_path(a.model);d=mujoco.MjData(m)
m.vis.global_.offwidth=960;m.vis.global_.offheight=540
renderer=mujoco.Renderer(m,height=540,width=960);camera=mujoco.MjvCamera()
camera.distance=3.;camera.azimuth=125;camera.elevation=-18
label=run/f'{a.label}-overlay.txt'
label.write_text(f'GPUFree S4000 | Warp-MUSA | {run.name}\n{a.label} | env 0 | {len(poses)*.02:.2f}s | 1x | pass {sum(x["walking_10s_passed"] for x in rows)}/{len(rows)}')
overlay=f"drawbox=x=0:y=0:w=iw:h=70:color=black@0.65:t=fill,drawtext=fontfile=/System/Library/Fonts/Menlo.ttc:textfile={label}:fontcolor=white:fontsize=18:x=18:y=14"
cmd=['/opt/homebrew/bin/ffmpeg','-hide_banner','-loglevel','error','-f','rawvideo','-vcodec','rawvideo','-pix_fmt','rgb24','-s','960x540','-r',str(fps),'-i','-','-vf',overlay,'-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','22','-movflags','+faststart',str(target)]
process=subprocess.Popen(cmd,stdin=subprocess.PIPE)
try:
    for q in poses[::stride]:
        d.qpos[:]=q;mujoco.mj_forward(m,d)
        camera.lookat[:]=[q[0],q[1],.65]
        renderer.update_scene(d,camera=camera)
        process.stdin.write(renderer.render().tobytes())
finally:
    renderer.close();process.stdin.close()
assert process.wait()==0
metadata={'video':target.name,'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
    'trajectory':source.name,'trajectory_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
    'environment':0,'fps':fps,'frames':len(poses[::stride]),'actual_seconds':len(poses[::stride])/fps,
    'physics':'MooreThreads/mujoco_warp_musa on GPUFree MTT S4000',
    'rendering':'Local CPU MuJoCo kinematics and OpenGL from recorded states; no mj_step integration',
    'renderer_mujoco_version':mujoco.__version__,'evaluation':row,'all_episodes_passed':sum(x['walking_10s_passed'] for x in rows)}
(run/f'{a.label}-video.json').write_text(json.dumps(metadata,indent=2)+'\n')
print(json.dumps(metadata,indent=2))
