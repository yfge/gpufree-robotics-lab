"""Keep the original official archives too, without touching extracted sources."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import urllib.request

root=Path(__file__).resolve().parents[1]
lock=json.loads((root/'packaging/source-lock.json').read_text())
dest=root/'source-archives';dest.mkdir(exist_ok=True)

def download(repo):
    url=f"https://codeload.github.com/MooreThreads/{repo['name']}/tar.gz/{repo['commit']}"
    path=dest/f"{repo['name']}-{repo['commit']}.tar.gz"
    if path.is_file():
        data=path.read_bytes()
    else:
        with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'GPUFree-Robotics-Lab'}),timeout=90) as response:data=response.read()
    digest=hashlib.sha256(data).hexdigest()
    assert digest==repo['archive_sha256'],repo['name']
    if not path.exists():path.write_bytes(data)
    return {'name':repo['name'],'file':str(path.relative_to(root)),'sha256':digest,'bytes':len(data),'url':url}

with ThreadPoolExecutor(max_workers=3) as pool:rows=list(pool.map(download,lock['repositories']))
(dest/'manifest.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(rows,indent=2))
