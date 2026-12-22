"""独立加载并评估，在全新物理状态上验收确定性策略。"""

import sys
import os
import json
import hashlib
from pathlib import Path

if not Path(__file__).with_name("train.py").exists():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import mujoco
from train import ActorCritic, G1WarpEnv, evaluate, digest
from measure import measure, write


def check():
    if len(sys.argv) != 6:
        raise SystemExit("用法: audit.py policy.pt 输出目录 标签 种子 adapter.json")
    policyfile, out, label, seed, config = sys.argv[1:]
    worlds = int(os.getenv("AUDIT_WORLDS", "10"))
    if worlds <= 0:
        raise ValueError("环境数必须大于零")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    policyfile = Path(policyfile)
    torch.set_num_threads(1)
    torch.manual_seed(230)
    torch.musa.manual_seed_all(230)
    data = torch.load(policyfile, map_location="cpu", weights_only=True)
    if data.get("gait_adapter") != json.loads(Path(config).read_text())["p"]:
        raise ValueError("策略与步态参数不匹配")
    policy = ActorCritic().to("musa").eval()
    policy.load_state_dict(data["policy"])

    def prohibit(*a, **kw):
        raise AssertionError("独立评估不得用 CPU 积分")

    mujoco.mj_step = prohibit
    env = G1WarpEnv(
        os.environ["MODEL"],
        worlds=worlds,
        seed=230,
        recipe="legged12-v7",
        speed=0.4,
        graph=True,
        reset_graph=True,
    )
    assert str(env.qpos.device) == "musa:0"
    from adapt import GaitAdapter

    env.adapter = GaitAdapter(env, config)
    record = dict(
        checkpoint=str(policyfile),
        checkpoint_sha256=hashlib.sha256(policyfile.read_bytes()).hexdigest(),
        policy_sha256=digest(policy),
        actor_sha256=digest(policy.actor),
        steps=data["steps"],
        seed=int(seed),
        backend=data["backend"],
        env_device=str(env.qpos.device),
        actor_device=str(next(policy.actor.parameters()).device),
        adapter=config,
        adapter_sha256=hashlib.sha256(Path(config).read_bytes()).hexdigest(),
    )
    write(out / "device.json", record)
    evaluate(policy, env, out, "reloaded", int(seed))
    measure(out, label)


if __name__ == "__main__":
    check()
