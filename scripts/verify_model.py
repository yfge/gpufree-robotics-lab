#!/usr/bin/env python3
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
lock = json.loads((root / "packaging/model.lock.json").read_text())
for item in lock["files"]:
    path = root / "reference/sources/menagerie" / item["path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], str(path)
(root / "artifacts").mkdir(parents=True, exist_ok=True)
(root / "artifacts/model-manifest.json").write_text(json.dumps(lock, indent=2))
print(f"Verified {len(lock['files'])} official model files at {lock['revision']}")
