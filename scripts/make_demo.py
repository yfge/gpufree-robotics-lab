"""GPUFree-branded video made only from recorded experiment frames and metrics."""
import json
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
ART=ROOT/'artifacts'
g1=ART/'g1-native-seed42-r2'
balance=ART/'pendulum-native-seed43-host-r2'
result=json.loads((balance/'result.json').read_text())
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
if not Path(FONT).exists():
    from matplotlib.font_manager import findfont
    FONT=findfont('DejaVu Sans')
GREEN=(104,237,187)

def text(im,xy,value,size=25,fill='white'):
    ImageDraw.Draw(im).text(xy,value,font=ImageFont.truetype(FONT,size),fill=fill)

def base(title):
    im=Image.new('RGB',(1280,720),(8,18,27))
    text(im,(35,20),'GPUFree',49,GREEN)
    text(im,(313,40),'Robotics Lab | Real MTT S4000 experiments',23)
    text(im,(35,108),title,29)
    text(im,(35,684),'GPUFree Pod  |  MUSA physics + PPO  |  CPU Mesa rendering',17,(148,181,194))
    return im

def frames(path,size):
    with imageio.get_reader(path) as reader:
        return [Image.fromarray(frame).resize(size) for frame in reader]

g1clip=frames(g1/'after.mp4',(900,506))
before=frames(balance/'before.mp4',(590,332))
after=frames(balance/'after.mp4',(590,332))
curve=Image.open(ART/'figures/native-training-curves.png').convert('RGB').resize((1160,387))
out=ART/'gpufree-musa-robotics-demo.mp4'
with imageio.get_writer(out,fps=25,codec='libx264',quality=8,macro_block_size=2) as writer:
    for index in range(100):
        im=base('Train robots in your browser on GPUFree')
        im.paste(g1clip[index%len(g1clip)].resize((800,450)) ,(35,165))
        text(im,(865,195),'Unitree G1',29,GREEN)
        text(im,(865,250),'29 actuators',23)
        text(im,(865,292),'Native MUSA',23)
        text(im,(865,334),'contact physics',23)
        text(im,(865,420),'G1 still falls.',23,(255,214,147))
        text(im,(865,457),'Walking not',23,(255,214,147))
        text(im,(865,494),'learned yet.',23,(255,214,147))
        text(im,(35,635),'Recorded evaluation clip repeated; no pretrained walking controller.',21)
        writer.append_data(np.asarray(im))
    for index in range(250):
        im=base('From random weights to a learned balance policy')
        text(im,(35,161),'BEFORE | random policy, short clip repeated',18)
        text(im,(654,161),'AFTER | trained in this GPUFree experiment',18,GREEN)
        im.paste(before[index%len(before)],(35,202))
        im.paste(after[min(index,len(after)-1)],(654,202))
        text(im,(35,558),f"131,072 real transitions | native MUSA physics and MUSA gradients",24)
        mean=sum(result['trained_lengths'])/len(result['trained_lengths'])
        text(im,(35,604),f"Independent evaluation: mean length {mean:.1f} / 1,000 steps",25,GREEN)
        writer.append_data(np.asarray(im))
        if index==140:im.save(ART/'gpufree-musa-demo-preview.jpg',quality=94)
    for index in range(150):
        im=base('Keep the curves, code, weights and failed attempts')
        im.paste(curve,(35,174))
        text(im,(35,596),'Real PPO optimization. Reproducible source and dependency versions.',23)
        text(im,(35,637),'G1 locomotion remains unfinished; two upstream collision tests still fail.',21,(255,214,147))
        writer.append_data(np.asarray(im))
    for index in range(125):
        im=base('Open GPUFree. Run the notebook. Inspect every result.')
        text(im,(76,236),'GPUFree',91,GREEN)
        text(im,(83,380),'Browser + Pod + Reproducible Robotics',36)
        text(im,(83,458),'Verified on this S4000 Pod',28)
        text(im,(83,512),'Fresh-image onboarding is the next acceptance step.',23,(169,194,204))
        writer.append_data(np.asarray(im))

(ART/'gpufree-musa-robotics-demo.srt').write_text('''1
00:00:00,000 --> 00:00:04,000
在 GPUFree 浏览器里，用国产 S4000 做机器人实验。
G1 原生接触物理已跑通；当前策略仍会跌倒。

2
00:00:04,000 --> 00:00:09,000
倒立摆从随机权重开始，真实完成 131072 次采样。
物理、策略与反向传播均使用 MUSA。

3
00:00:09,000 --> 00:00:14,000
画面来自本轮训练的真实评估轨迹。
CPU Mesa 负责渲染，训练曲线与权重全部留存。

4
00:00:14,000 --> 00:00:20,000
源码、依赖版本、失败记录、原始数据均可核对。
G1 尚未学会行走，仍有两项上游碰撞测试失败。

5
00:00:20,000 --> 00:00:25,000
GPUFree 算力自由：在浏览器打开机器人训练实验。
本次 Pod 已验证，新镜像开箱体验仍待验收。
''')
print(out)
