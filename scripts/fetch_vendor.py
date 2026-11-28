#!/usr/bin/env python3
"""Retrieve the official pinned MUSA implementation and both submodules."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import tarfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "artifacts").mkdir(parents=True, exist_ok=True)
lock = json.loads((ROOT / "packaging/source-lock.json").read_text())


def download(repo):
    url = f"https://codeload.github.com/MooreThreads/{repo['name']}/tar.gz/{repo['commit']}"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent":"GPUFree-Robotics-Lab"}), timeout=90) as response:
                blob = response.read()
            expected=repo.get("archive_sha256")
            if expected and hashlib.sha256(blob).hexdigest()!=expected:
                raise RuntimeError("Official archive SHA256 differs from the recorded lock")
            print(f"Downloaded {repo['name']}: {len(blob)} bytes", flush=True)
            return repo, blob
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)


with ThreadPoolExecutor(max_workers=3) as pool:
    archives = list(pool.map(download, lock["repositories"]))
manifest = []
for repo, blob in archives:
    dest = ROOT / repo["path"]
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as archive:
        prefix = repo["name"] + "-" + repo["commit"]
        for member in archive.getmembers():
            parts = Path(member.name).parts
            assert parts[0] == prefix and ".." not in parts
            if len(parts) == 1:
                continue
            assert member.isfile() or member.isdir(), member.name
            member.name = str(Path(*parts[1:]))
            if hasattr(tarfile, "data_filter"):
                archive.extract(member, dest, filter="data")
            else:
                archive.extract(member, dest)
    manifest.append({**repo, "archive_url": f"https://codeload.github.com/MooreThreads/{repo['name']}/tar.gz/{repo['commit']}", "archive_sha256":hashlib.sha256(blob).hexdigest(),"archive_bytes":len(blob)})
(ROOT / "artifacts/source-download.json").write_text(json.dumps(manifest,indent=2))
print("Official source and pinned submodules extracted", flush=True)
