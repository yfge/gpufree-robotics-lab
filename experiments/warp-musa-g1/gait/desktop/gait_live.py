"""在 MUSA 上运行 G1 续训版策略，逐帧输出第 0 个世界的实测状态。"""

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "gait/code20"
MODEL = ROOT / "runtime/models/unitree_g1/scene_mjx.xml"
DELIVERY = ROOT / "gait" / "delivery"
WEIGHTS = DELIVERY / "policy.pt"
ADAPTER = DELIVERY / "adapter.json"
MANIFEST = DELIVERY / "manifest.json"
SEED = 230
EVAL_SEED = 20261213
WORLDS = 10
STEPS = 500
DT = 0.02


def emit(prefix, obj, stream):
    line = json.dumps(obj, allow_nan=False, separators=(",", ":"))
    print(prefix + " " + line, file=stream, flush=True)


def run_episode(env, policy, episode, np, torch, manifest):
    # 按原独立评估重置全部世界，单独抽取 0 号世界供桌面显示。
    env.rng = np.random.default_rng(EVAL_SEED)
    env.reset(torch.ones(WORLDS, device="musa", dtype=torch.bool))
    start = deadline = time.monotonic()
    for step in range(1, STEPS + 1):
        action = policy.actor(env.observe())
        _, _, _, info = env.step(action, record=True)
        # 取自动重置之前的终帧，避免把新一轮初始姿态计入上一轮。
        state = info["state"]
        result = next((r for r in info["episodes"] if r["environment"] == 0), None)
        sim_seconds = float(state["time"][0])
        if abs(sim_seconds - step * DT) > 1e-3:
            raise RuntimeError(f"G1 仿真时钟不连续，步数 {step}，时刻 {sim_seconds}")
        frame = {
            "step": step,
            "qpos": state["qpos"][0].tolist(),
            "feet": state["feet"][0].tolist(),
            "fallen": bool(result and result["fell"]),
            "episode": episode,
        }
        # 物理步长固定。若实时计算落后，则降低播放速度，保留每一帧。
        deadline += DT
        now = time.monotonic()
        if deadline > now:
            time.sleep(deadline - now)
        elif now - deadline > DT:
            deadline = now
        emit("G1FRAME", frame, sys.stdout)
        if result is not None:
            passed = (
                step == STEPS
                and not result["fell"]
                and result["forward_distance_m"] >= 1
                and result["foot_alternations"] >= 6
            )
            emit(
                "G1SUMMARY",
                {
                    **result,
                    "episode": episode,
                    "eval_seed": EVAL_SEED,
                    "worlds": WORLDS,
                    "sim_seconds": sim_seconds,
                    "wall_seconds": time.monotonic() - start,
                    "walking_10s_passed": passed,
                    "device": str(env.qpos.device),
                    "checkpoint_sha256": manifest["checkpoint_sha256"],
                    "adapter_sha256": manifest["adapter_sha256"],
                    "policy_sha256": manifest["policy_sha256"],
                },
                sys.stderr,
            )
            return passed
    raise RuntimeError("第 0 个世界在第 500 步没有返回回合结果")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="只运行一轮并报告验收结果")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    payload = WEIGHTS.read_bytes()
    if hashlib.sha256(ADAPTER.read_bytes()).hexdigest() != manifest["adapter_sha256"]:
        raise RuntimeError("G1 续训版步态适配参数 SHA-256 不匹配")
    if hashlib.sha256(payload).hexdigest() != manifest["checkpoint_sha256"]:
        raise RuntimeError("G1 续训版权重文件 SHA-256 不匹配")
    if not MODEL.is_file() or not (SOURCE / "train.py").is_file():
        raise FileNotFoundError(f"请检查 G1 模型与训练源码目录 {ROOT}")

    # 仅导入原实验的网络和环境定义，不执行训练入口。
    sys.path.insert(0, str(SOURCE))
    import numpy as np
    import torch
    from train import ActorCritic, G1WarpEnv, digest

    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.musa.manual_seed_all(SEED)
    checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    policy = ActorCritic().to("musa").eval()
    policy.load_state_dict(checkpoint["policy"], strict=True)
    if digest(policy) != manifest["policy_sha256"]:
        raise RuntimeError("加载到 MUSA 的 G1 策略参数 SHA-256 不匹配")
    env = G1WarpEnv(
        MODEL, worlds=WORLDS, seed=SEED, recipe="legged12-v7", speed=0.4, graph=True, reset_graph=True
    )
    from adapt import GaitAdapter

    env.adapter = GaitAdapter(env, ADAPTER)
    with torch.no_grad():
        episode = 1
        while True:
            passed = run_episode(env, policy, episode, np, torch, manifest)
            if args.once:
                return 0 if passed else 1
            time.sleep(0.8)
            episode += 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
