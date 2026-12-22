#!/usr/bin/env bash
# 从总安装入口调用。仅安装程序时设 G1_SKIP_SHORTCUTS=1。
set -eo pipefail
if [[ $# != 1 || "$1" != /* || ! -d "$1" ]]; then
    echo '用法：bash desktop/install.sh /已存在的/g1-lab' >&2
    exit 2
fi
python3 - "$(cd "$(dirname "$0")" && pwd)" "$1" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

src = Path(sys.argv[1])
root = Path(sys.argv[2]).resolve()
if root == Path("/") or any(ord(char)<32 for char in str(root)):
    raise SystemExit("请指定有效的 G1 实验目录")
demo = root/"demo"
if demo.is_symlink():
    raise SystemExit(f"未写入符号链接目录 {demo}")

# 旧版 app.py、live.py、panel.py 与其资源均不在安装清单内。
files = (
    "gait-demo.sh", "train-view.sh", "gait_app.py", "gait_live.py", "gait_panel.py",
    "gait_scene.py", "train_view.py", "compare.py", "gait-icon.svg", "train-icon.svg", "gait-style.qss",
)
contents = {demo/f: (src/f).read_bytes() for f in files}
state = demo/".gait-desktop.json"
if state.is_symlink():
    raise SystemExit(f"未写入符号链接 {state}")
# 首次从 2026-12-22 原始实验包升级时，用实测源码摘要识别四个新版文件。
known = {
    "gait_app.py": "36641fb48c759345397914f674863871cd9c64351afa94f743fb73d27853c1ec",
    "gait_live.py": "52f6c4b7664aaebf90123e4eb8b958a08f6abea1cc7fab3fa400657aee2ddf1f",
    "train_view.py": "37558f5390f8bae57e7bb4bf18831cb66b989be8c6f35f0bce3102321f6be2ae",
    "compare.py": "ec28bc073db549064406dbbbb29dbcc53aba66368a58e7b53b7e10d1c270cb08",
}
if state.exists():
    known.update(json.loads(state.read_text()))

def digest(data):
    return hashlib.sha256(data).hexdigest()

if os.environ.get("G1_SKIP_SHORTCUTS") != "1":
    desktop = Path.home()/"Desktop"
    shortcuts = [
        ("Gait", "G1 续训版行走", "回放或在 S4000 上运行续训策略", "demo/gait-demo.sh", "gait-icon.svg"),
        ("Train", "G1 步态训练", "查看采样、训练曲线和评估结果", "demo/train-view.sh", "train-icon.svg"),
        ("Compare", "G1 步态对比", "循环播放原版与续训版的对照视频", "gait/delivery/compare.sh", "gait-icon.svg"),
        ("More", "G1 再训练一轮", "双击后使用 GPU 从交付版开始一轮独立训练", "gait/continue.sh", "train-icon.svg"),
    ]
    for key, name, comment, relative, icon in shortcuts:
        target = desktop/f"GPUFree-G1-{key}.desktop"
        # Exec 对路径整体加双引号，保留空格，桌面项解析时 %% 表示一个百分号。
        command = str(root/relative).replace("%", "%%")
        command = "".join("\\"+c if c in '\\"$`' else c for c in command).replace("\\","\\\\")
        folder = str(root).replace("\\","\\\\")
        text = f"""[Desktop Entry]
Version=1.0
Type=Application
Name={name}
Comment={comment}
Exec="{command}"
Path={folder}
Icon={folder}/demo/{icon}
Terminal=false
StartupNotify=false
Categories=Education;
"""
        # 保留早期部署中已经指向同一入口的桌面快捷方式。
        if target.is_file() and not target.is_symlink() and target.name not in known:
            if f"Exec={root/relative}" in target.read_text().splitlines() and os.access(target, os.X_OK):
                continue
        contents[target] = text.encode()

# 在写入任何文件前检查全部冲突。只更新已有安装器记录或原始包可识别的版本。
changed = {}
records = dict(known)
for path, data in contents.items():
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise SystemExit(f"保留同名非普通文件 {path}，安装中止")
    records[path.name] = digest(data)
    executable = path.suffix in (".sh", ".desktop")
    if path.exists():
        old = path.read_bytes()
        if old == data and (not executable or os.access(path, os.X_OK)):
            continue
        if old != data and digest(old) != known.get(path.name):
            raise SystemExit(f"保留已有或已修改的文件 {path}，请核对后重试")
    changed[path] = data

metadata = (json.dumps(records, sort_keys=True, indent=2)+"\n").encode()
if not state.exists() or state.read_bytes()!=metadata:
    changed[state] = metadata
demo.mkdir(exist_ok=True)
(root/"logs").mkdir(exist_ok=True)
old_files = [p for p in changed if p.exists()]
if old_files:
    backup = Path(tempfile.mkdtemp(prefix=".gait-backup-", dir=demo))
    for path in old_files:
        shutil.copy2(path,backup/path.name)
    print("续训版原文件已备份至", backup)
for path, data in changed.items():
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
        tmp.write(data)
    try:
        os.chmod(tmp.name,0o755 if path.suffix in (".sh",".desktop") else 0o644)
        os.replace(tmp.name,path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
print("G1 桌面程序已就绪", demo)
PY
