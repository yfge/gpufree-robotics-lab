"""将仓库程序安装到已解压 R20 数据的 G1 实验目录。保留历史代码、模型和轨迹。"""

import argparse
import hashlib
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
KNOWN = {
    "continue.sh": "fe03f0d2919ce06ddb981a078664fa58930af049945f25a862bd6508f8f5e6b7",
    "delivery/repeat.sh": "029325141d5a483e46c486917a1ccd139f96749fcfd0f2d4c5647426457385ec",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def install(root):
    gait = root / "gait"
    delivery = gait / "delivery"
    manifest = json.loads((HERE / "manifest.json").read_text())
    if json.loads((delivery / "manifest.json").read_text()) != manifest:
        raise SystemExit("需要与仓库匹配的 R20 实验包")
    for name, field in (("policy.pt", "checkpoint_sha256"), ("adapter.json", "adapter_sha256")):
        if digest(delivery / name) != manifest[field]:
            raise SystemExit("文件校验失败 " + name)
    for file in (
        "env.sh",
        "runtime/.venv/bin/python",
        "runtime/models/unitree_g1/scene_mjx.xml",
        "gait/plan.json",
        "gait/delivery/G1-compare.mp4",
        "gait/delivery/reloaded-trajectories.npz",
        "gait/delivery/reloaded-evaluation.json",
        "gait/run/r17/live.npz",
    ):
        if not (root / file).is_file():
            raise SystemExit("缺少实验文件 " + file)
    for key in ("00-r14", "R20-A"):
        stats = json.loads((gait / "results" / key / "metrics.json").read_text())
        if not (gait / stats["summary"]["path"]).is_file():
            raise SystemExit("缺少回放轨迹 " + key)
    for key, prefix in (
        ("r01-random-pilot", "before"),
        ("r07-v4-weight-shift", "after"),
        ("r14-independent-seed20261213", "reloaded"),
    ):
        for suffix in ("evaluation.json", "trajectories.npz"):
            if not (root / "records" / key / (prefix + "-" + suffix)).is_file():
                raise SystemExit("缺少历史演示数据 " + key)

    # 训练器只维护一份，运行目录中的副本可与每轮检查点一起保存。
    files = {
        "code20/" + name: HERE.parent / name
        for name in ("train.py", "adapt.py", "g1_warp_env.py", "g1_scratch_recipe.py", "verify_results.py")
    }
    files.update({"code20/" + name: HERE / name for name in ("audit.py", "measure.py", "status.py")})
    files.update(
        {
            "continue.sh": HERE / "continue.sh",
            "delivery/repeat.sh": HERE / "repeat.sh",
            "delivery/compare.sh": HERE / "compare.sh",
        }
    )
    state = gait / ".r20-install.json"
    known = dict(KNOWN)
    if state.exists():
        known.update(json.loads(state.read_text()))
    if any(d.is_symlink() for d in (gait, delivery, gait / "code20", state)):
        raise SystemExit("请使用独立的 gait 工作目录")
    changed = []
    for rel, source in files.items():
        target = gait / rel
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise SystemExit(f"保留已有非普通文件 {target}")
        if target.exists():
            old = digest(target)
            if old == digest(source):
                continue
            if old != known.get(rel):
                raise SystemExit(f"检测到本地改动，保留 {target}")
        changed.append(rel)

    backup = None
    for rel in changed:
        target = gait / rel
        if target.exists():
            if backup is None:
                backup = Path(tempfile.mkdtemp(prefix=".r20-backup-", dir=gait))
                print("备份位置", backup)
            (backup / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, backup / rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
            temp.write(files[rel].read_bytes())
        os.chmod(temp.name, 0o755 if rel.endswith(".sh") else 0o644)
        os.replace(temp.name, target)
    state.write_text(json.dumps({k: digest(v) for k, v in files.items()}, indent=2) + "\n")
    if not (gait / "live.npz").exists():
        (gait / "live.npz").symlink_to("run/r17/live.npz")
    if not (gait / "status.json").exists():
        subprocess.run([sys.executable, str(gait / "code20/status.py"), "--once"], check=True)
    subprocess.run(["bash", str(HERE / "desktop/install.sh"), str(root)], check=True)
    print("R20 已就绪", root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    install(parser.parse_args().root.resolve())
