"""Label the actual ten-second evaluation video with GPUFree provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]

def font(size,bold=False):
    candidates=([Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'),Path('/System/Library/Fonts/Supplemental/Arial Bold.ttf')]
                if bold else [Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'),Path('/System/Library/Fonts/Supplemental/Arial.ttf')])
    return ImageFont.truetype(str(next(p for p in candidates if p.exists())),size)

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--out',required=True)
    p.add_argument('--evaluation',help='Independent native MUSA evaluation; required for scratch results')
    a=p.parse_args();run=ROOT/a.run;dest=ROOT/a.out;dest.parent.mkdir(parents=True,exist_ok=True)
    assert not dest.exists(),'Choose a new output path'
    result=json.loads((run/'result.json').read_text())
    scratch=not result['pretrained_weights']
    source=ROOT/a.evaluation if a.evaluation else run;label='reloaded' if a.evaluation else 'after'
    verified=json.loads((source/'result.json').read_text())
    assert verified['walking_10s_episodes_passed']==10
    if scratch:
        assert a.evaluation,'Scratch demo must use independent native physics evidence'
        proof=json.loads((source/'independent-verification.json').read_text())
        assert proof['from_random_weights_walking_achieved'] and proof['native_physics_time_checked']
        assert verified['saved_policy_state_sha256']==result['after_sha256']
    q=np.load(source/f'{label}-trajectory.npz')['qpos'];assert q.shape==(500,36)
    reader=imageio.get_reader(source/f'{label}.mp4');fps=float(reader.get_meta_data()['fps']);assert abs(fps-25)<1e-6
    note=('Official pretrained base controller retained' if result['pretrained_weights'] else 'Random-init policy; no pretrained actor')
    method='Native MUSA physics + actual PPO residual fine-tuning' if not scratch else 'Random-init PPO on S4000 | Native MUSA physics evaluation'
    if scratch:
        lineage=json.loads((run/'scratch-lineage-verification.json').read_text())
        mixed=any(json.loads((ROOT/row['run']/'arguments.json').read_text()).get('physics')=='cpu' for row in lineage['root_to_final'])
        if mixed:note='CPU physics curriculum; all policy updates on MUSA'
    frames=0
    with imageio.get_writer(dest,fps=25,codec='libx264',macro_block_size=2,quality=8) as writer:
        for frame in reader:
            canvas=Image.new('RGB',(1280,800),'#08141e');canvas.paste(Image.fromarray(frame).resize((960,540)),(160,145))
            draw=ImageDraw.Draw(canvas)
            for xy,text,size,color,bold in [((42,14),'GPUFree',52,'#66edbb',True),((360,35),'ROBOTICS LAB / MTT S4000',21,'#c5dbe1',False),
                    ((42,86),'G1: learned walking from random weights' if scratch else 'G1: 10 seconds of real walking',31,'#eef9f7',True),((42,688),method,22,'#c5dbe1',False),
                    ((42,735),note+' | 25 fps | 1x speed',19,'#a8c8d1',False)]:
                draw.text(xy,text,font=font(size,bold),fill=color)
            writer.append_data(np.asarray(canvas));frames+=1
            if frames==125:canvas.save(dest.with_suffix('.jpg'),quality=94)
    reader.close();assert frames==250,'The input must be the complete ten-second evaluation'
    (dest.with_suffix('.srt')).write_text('1\n00:00:00,000 --> 00:00:03,000\nGPUFree · MTT S4000：G1 连续十秒行走实测\n\n2\n00:00:03,000 --> 00:00:06,000\n'+('官方预训练基策略冻结，MUSA 上真实 PPO 残差微调' if result['pretrained_weights'] else '从随机权重开始，在 MUSA 上执行真实 PPO 训练')+'\n\n3\n00:00:06,000 --> 00:00:10,000\n训练后 10/10 回合走满十秒，原始评估轨迹一倍速播放\n')
    metadata={'frames':frames,'fps':25,'seconds':frames/25,'training_run':str(run.relative_to(ROOT)),
              'source_evaluation':str(source.relative_to(ROOT)),'training_type':result['training_type'],
              'training_method_label':method,'provenance_label':note,'output':str(dest.relative_to(ROOT)),
              'source_files_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in [run/'policy.zip',source/f'{label}-trajectory.npz',source/f'{label}.mp4']}}
    dest.with_suffix('.metadata.json').write_text(json.dumps(metadata,indent=2));print(json.dumps(metadata))

if __name__=='__main__':main()
