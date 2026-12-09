"""Fetch the pinned official G1 model; refuse files that fail the model lock."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from urllib.request import urlopen

parser = argparse.ArgumentParser()
parser.add_argument('--lock', required=True)
parser.add_argument('--dest', required=True)
args = parser.parse_args()
lock = json.loads(Path(args.lock).read_text())
assert lock['repository'] == 'https://github.com/google-deepmind/mujoco_menagerie'
assert lock['revision'] == '79a68d43c43bf2a2b281495be4c0fe7759506db2'
root = Path(args.dest).resolve()
for item in lock['files']:
    relative = PurePosixPath(item['path'])
    assert relative.parts[0] == 'unitree_g1' and '..' not in relative.parts
    path = root / relative
    if path.exists():
        data = path.read_bytes()
    else:
        url = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{lock['revision']}/{relative}"
        with urlopen(url, timeout=90) as response:
            data = response.read()
    assert len(data) == item['bytes'], str(relative)
    assert hashlib.sha256(data).hexdigest() == item['sha256'], str(relative)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
print(f"Verified {len(lock['files'])} official G1 files at {lock['revision']}")
