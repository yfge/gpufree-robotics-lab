#!/bin/bash
# 只读加载交付策略，在独立目录记录每次实际 MUSA 评估。
set -eo pipefail
cd "$(dirname "$0")/../.."
gpu=${MUSA_VISIBLE_DEVICES:-0}
source env.sh
export MUSA_VISIBLE_DEVICES="$gpu"
cd gait
seed=${1:-20261227}
[[ "$seed" =~ ^[0-9]+$ ]] || { echo "种子应为非负整数" >&2; exit 2; }
name="retest-$seed-$(date +%Y%m%d-%H%M%S)-$$"
python - <<'PY'
import json,hashlib,pathlib
p=pathlib.Path('delivery')
d=json.loads((p/'manifest.json').read_text())
for name,key in [('adapter.json','adapter_sha256'),('policy.pt','checkpoint_sha256')]:
    if hashlib.sha256((p/name).read_bytes()).hexdigest()!=d[key]:
        raise ValueError('交付文件校验失败 '+name)
PY
python -u code20/audit.py delivery/policy.pt "retests/$name" "$name" "$seed" delivery/adapter.json
python code20/verify_results.py --run "retests/$name" --label reloaded >"retests/$name/report.log"
python - "retests/$name" <<'PY'
from pathlib import Path
import json,sys
d=Path(sys.argv[1])
r=json.loads((d/'reloaded-trajectory-audit.json').read_text())
print('结果',d,'通过',r['passed'],'/',r['requested'])
sys.exit(int(r['passed']!=r['requested']))
PY
