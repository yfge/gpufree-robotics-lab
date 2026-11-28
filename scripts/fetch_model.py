"""Fetch the official G1 model from the checked-in immutable SHA256 lock."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def main():
    lock = json.loads((ROOT / 'packaging/model.lock.json').read_text())
    base = ROOT / 'reference/sources/menagerie'
    revision = lock['revision']
    if len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision):
        raise ValueError('An immutable Git commit is required')

    def fetch(item):
        relative = Path(item['path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe model path')
        dest = base / relative
        if dest.exists():
            if hashlib.sha256(dest.read_bytes()).hexdigest() != item['sha256']:
                raise RuntimeError(f'Refusing to overwrite modified model: {relative}')
            return
        url = f'https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{revision}/{relative.as_posix()}'
        for attempt in range(3):
            try:
                request = urllib.request.Request(url, headers={'User-Agent':'GPUFree-Robotics-Lab'})
                with urllib.request.urlopen(request, timeout=60) as response:
                    blob = response.read()
                if len(blob) != item['bytes'] or hashlib.sha256(blob).hexdigest() != item['sha256']:
                    raise RuntimeError(f'Model digest mismatch: {relative}')
                dest.parent.mkdir(parents=True, exist_ok=True)
                temporary = dest.with_name(dest.name + '.download')
                temporary.write_bytes(blob)
                temporary.replace(dest)
                return
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, lock['files']))
    print(f'GPUFree: fetched/verified {len(lock["files"])} G1 files at {revision}')


if __name__ == '__main__':
    main()
