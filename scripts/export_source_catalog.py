"""Publish a complete, checksummed view of project-owned source/config files."""
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]

def source_paths():
    paths=set()
    for directory in ['scripts','packaging']:
        for p in (ROOT/directory).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc':paths.add(p)
    paths.update(ROOT.glob('requirements*.txt'))
    paths.update(p for p in ROOT.glob('*.ipynb') if '.executed.' not in p.name and '.quick.' not in p.name)
    return sorted(paths)

def main():
    entries=[];parts=['# GPUFree Robotics Lab：项目源码全文\n',
        '本附录逐文件展示项目脚本、笔记本、构建配置、补丁和依赖锁。固定的 MooreThreads/axInfra 原生源码与 G1 模型另随完整源码包提供；厂商 SDK/Torch 仍由匹配的 GPUFree 基础镜像提供。\n']
    for p in source_paths():
        text=p.read_text();relative=str(p.relative_to(ROOT));sha=hashlib.sha256(p.read_bytes()).hexdigest()
        language='python' if p.suffix=='.py' else 'bash' if p.suffix=='.sh' else 'json' if p.suffix in ('.json','.ipynb') else 'diff' if p.suffix=='.patch' else 'text'
        entries.append({'path':relative,'bytes':p.stat().st_size,'sha256':sha,'language':language})
        fence='`'*max(3,max((len(x) for x in re.findall(r'`+',text)),default=0)+1)
        parts.append(f'## {relative}\n\nSHA256：`{sha}`\n\n<details>\n<summary>展开完整源码</summary>\n\n{fence}{language}\n{text.rstrip()}\n{fence}\n\n</details>\n')
    (ROOT/'docs/source-catalog.json').write_text(json.dumps({'scope':'All project scripts, notebooks, build configuration, patches and dependency locks; upstream implementation is in the source archive.','training_baseline':'v0.1.0','files':entries},indent=2))
    (ROOT/'docs/full-source.md').write_text('\n'.join(parts))
    print('Exported full project source:',len(entries),'files')

if __name__=='__main__':main()
