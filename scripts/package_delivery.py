"""Create a scoped, checksummed source/evidence archive; omit env/build caches."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tarfile

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--out',required=True);args=p.parse_args()
out=Path(args.out).resolve();assert not out.exists(),str(out)
names=['README.md','THIRD_PARTY_NOTICES.md','requirements.txt','Browser_Lab.ipynb','Browser_Lab.executed.ipynb',
       'scripts','sources','reference','source-archives','sysroot','sysdeps/debs','packaging','docs','web','artifacts']
paths=set()
manifest_path=ROOT/'artifacts/file-manifest.json'
for name in names:
    item=ROOT/name
    assert item.exists(),name
    paths.add(item)
    if item.is_dir():paths.update(item.rglob('*'))
selected=[];entries=[]
for path in sorted(paths):
    relative=path.relative_to(ROOT)
    if relative==Path('artifacts/package-delivery.log') or path==manifest_path or '__pycache__' in relative.parts or path.name.startswith('._') or path.suffix=='.pyc' or path.name=='.DS_Store':continue
    selected.append(path)
    if path.is_symlink():
        assert path.resolve().is_relative_to(ROOT),str(relative)
        entries.append({'path':str(relative),'type':'symlink','target':os.readlink(path)})
    elif path.is_file():
        entries.append({'path':str(relative),'type':'file','bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
manifest_path.write_text(json.dumps({'scope':'Pinned source, private render dependencies, scripts and observed evidence. Excludes venv/build caches.','entries':entries},indent=2))
selected.append(manifest_path)
out.parent.mkdir(parents=True,exist_ok=True)
with tarfile.open(out,'w:gz',compresslevel=6,dereference=False) as package:
    for path in selected:package.add(path,arcname=str(path.relative_to(ROOT)),recursive=False)
digest=hashlib.sha256(out.read_bytes()).hexdigest()
out.with_suffix(out.suffix+'.sha256').write_text(digest+'  '+out.name+'\n')
print(json.dumps({'archive':str(out),'bytes':out.stat().st_size,'sha256':digest,'manifest_entries':len(entries)},indent=2))
