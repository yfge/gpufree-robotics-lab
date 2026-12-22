#!/usr/bin/env bash
# 用户双击后才启动这一轮训练。使用独立目录和进程锁，保留交付版和所有历史记录。
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
root="$PWD/gait"
mkdir -p "$root/retrains"
exec 8>"$root/retrains/active.lock"
if ! flock -n 8; then
    wmctrl -a 'GPUFree G1 · 单轮续训' || true
    exit 0
fi
job=$(mktemp -d "$root/retrains/$(date +%Y%m%d-%H%M%S)-XXXXXX")
exec >> "$job/session.log" 2>&1
export G1_GAIT_ROOT="$job"
mkdir -p "$job"/{code,results,run}
cp "$root"/code20/{train.py,g1_warp_env.py,g1_scratch_recipe.py,adapt.py,audit.py,measure.py,verify_results.py,status.py} "$job/code/"
cp "$root"/delivery/adapter.json "$job/code/"
cp -r "$root/results/00-r14" "$job/results/"
cp -r "$root/results/R20-A" "$job/results/"
ln -s run/extra/live.npz "$job/live.npz"
cd "$job"
printf '%s\n' '{"runs":["extra"],"total":262144,"label":"单轮 PPO","message":"独立练习，交付权重不会被覆盖。"}' > plan.json
python code/status.py --once
if [[ "${G1_HEADLESS:-0}" != 1 ]]; then
    "$G1_ROOT/demo/train-view.sh" 8>&- </dev/null &
fi
python -u code/status.py &
watcher=$!
finish(){
    rc=$?
    if [[ "$rc" == 0 ]]; then state=done; else state=failed; fi
    printf '{"runs":["extra"],"total":262144,"label":"单轮 PPO","state":"%s","message":"交付权重未变，检查本轮评估以确认是否改善。"}\n' "$state" > plan.tmp
    mv plan.tmp plan.json
    wait "$watcher" || true
}
trap finish EXIT
seed=$(( $(date +%s) % 1000000000 ))
python -u code/train.py --gait-adapter code/adapter.json --separate-eval --model "$MODEL" --worlds 512 --steps 262144 --rollout 32 --batch 2048 --epochs 3 \
    --lr .000003 --reset-logstd -3 --entropy .0001 --reset-graph --seed "$seed" --recipe legged12-v7 \
    --resume "$root/delivery/policy.pt" --note "续训版独立小步微调" --out run/extra
echo 0 > extra.exit
python -u code/audit.py run/extra/policy.pt results/extra "本轮" 20261213 code/adapter.json
python code/verify_results.py --run results/extra --label reloaded
