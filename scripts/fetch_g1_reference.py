"""Download the separately identified official G1 walking reference."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--without-policy',action='store_true');args=p.parse_args()
    lock=json.loads((ROOT/'packaging/playground-g1.lock.json').read_text())
    out=ROOT/'reference/playground-g1';out.mkdir(parents=True,exist_ok=True)
    def fetch(item):
        path=out/Path(item['path']).name
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
                raise RuntimeError(f'Refusing modified reference: {path.name}')
            return
        with urllib.request.urlopen(item['url'],timeout=90) as response:blob=response.read()
        if len(blob)!=item['bytes'] or hashlib.sha256(blob).hexdigest()!=item['sha256']:
            raise RuntimeError(f'Reference SHA256 differs: {path.name}')
        temporary=path.with_name(path.name+'.download');temporary.write_bytes(blob);temporary.replace(path)
    selected=[item for item in lock['files'] if not (args.without_policy and item['path'].endswith('.onnx'))]
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(fetch,selected))
    (out/'reference.lock.json').write_text(json.dumps(lock,indent=2))
    print('Official G1 model/source verified; pretrained policy download skipped.' if args.without_policy else 'Official pretrained G1 reference verified. It is not a locally trained policy.')

if __name__=='__main__':main()
