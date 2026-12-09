from pathlib import Path
import io, json, os, subprocess
from paths import workspace as base, export_root, repository
os.environ['MPLCONFIGDIR']=str(export_root/'matplotlib-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image, ImageDraw, ImageFont
export=export_root
assets=export/'final-release-assets'
public=repository/'docs/assets/warp-musa-g1'
public.mkdir(exist_ok=True)
font=os.environ.get('GPUFREE_FONT_PATH','/System/Library/Fonts/STHeiti Medium.ttc')
assert Path(font).is_file(),'Set GPUFREE_FONT_PATH to an available CJK font'
fp=FontProperties(fname=font)
plt.rcParams.update({'font.family':fp.get_name(),'axes.unicode_minus':False,'font.size':11})
from matplotlib import font_manager
font_manager.fontManager.addfont(font)
s=json.loads((export/'rounds01-14-summary.json').read_text())
fig, axes=plt.subplots(2,1,figsize=(10,7),layout='constrained')
x=list(range(1,15))
for ax in axes:
    ax.set_facecolor('#f4f8f8');ax.spines[['top','right']].set_visible(False)
    ax.set_xticks(x);ax.grid(axis='y',alpha=.18)
axes[0].vlines(x,[r['forward_distance_min_m'] for r in s],[r['forward_distance_max_m'] for r in s],lw=6,color='#199e84')
axes[0].scatter(x,[(r['forward_distance_min_m']+r['forward_distance_max_m'])/2 for r in s],c='#087666',s=32)
axes[0].axhline(1,color='#d77b29',ls='--',label='验收门槛：前进至少1米')
axes[0].set(ylabel='世界 +X 前进距离 / 米',title='GPUFree S4000 · 14轮保存策略的10回合评估范围')
axes[0].legend(loc='upper left',frameon=False)
axes[1].bar(x,[r['optimizer_updates'] for r in s],color=['#199e84' if i<10 else '#d77b29' if i<12 else '#087666' for i in x])
axes[1].set(ylabel='实际 Adam 更新次数',xlabel='正式训练轮次',title='增加采样不一定增加有效更新：第13/14轮降低学习率后恢复更新')
fig.savefig(public/'rounds-distance-and-updates.png',dpi=180)
plt.close(fig)

fig,ax=plt.subplots(figsize=(10,4.8),layout='constrained')
ax.set_axis_off()
nodes=[('r01→r02','随机起源\n复位Graph'),('r04→r07','扩大采样\n学会原地交替'),('r10→r12中途','世界X与朝向\n累计26,345,472'),('r14','lr 3e-5\n再采样4,194,304')]
for i,(title,desc) in enumerate(nodes):
    pos=.12+i*.255
    ax.text(pos,.75,title+'\n'+desc,ha='center',va='center',fontsize=12,bbox=dict(boxstyle='round,pad=.65',fc='#e6f5f0',ec='#149d80'))
    if i<3:ax.annotate('',xy=(pos+.17,.75),xytext=(pos+.10,.75),arrowprops=dict(arrowstyle='->',color='#149d80',lw=2))
ax.text(.5,.31,'全链路：Warp-MUSA GPU物理 + S4000 PPO推理 / 反传 / Adam',ha='center',fontsize=14,color='#087666')
ax.text(.5,.12,'两个新进程独立验收：20/20 × 10秒；1.20–1.49米；15次脚步交替',ha='center',fontsize=13)
ax.set_title('GPUFree · 从随机权重到独立行走验收',fontsize=18,loc='left')
fig.savefig(public/'success-chain.png',dpi=180)
plt.close(fig)

manifest=json.loads((assets/'video-manifest.json').read_text())
canvas=Image.new('RGB',(1280,1024),'#10262d');draw=ImageDraw.Draw(canvas)
label_font=ImageFont.truetype(font,17)
for i,c in enumerate(manifest['clips']):
    timestamp=max(.1,c['duration_seconds']/2)
    data=subprocess.check_output(['ffmpeg','-loglevel','error','-ss',str(timestamp),'-i',str(export/'full'/c['file']),'-frames:v','1','-vf','scale=320:180','-f','image2pipe','-vcodec','png','-'])
    img=Image.open(io.BytesIO(data)).convert('RGB')
    col,row=i%4,i//4;px,py=col*320,row*256
    canvas.paste(img,(px,py+35))
    label='初始随机策略' if not c['round'] else f"第{c['round']:02}轮 · 完整环境0"
    draw.text((px+10,py+5),label,font=label_font,fill='#50ddbd')
    draw.text((px+10,py+220),f"原速 {c['duration_seconds']:.2f}s",font=label_font,fill='white')
canvas.save(assets/'all-rounds-contact-sheet.jpg',quality=90)
for name in ['rounds-distance-and-updates.png','success-chain.png']:
    import shutil
    shutil.copy2(public/name,assets/name)
print('Created two evidence figures and actual 15-clip contact sheet')
