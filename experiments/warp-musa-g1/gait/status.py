import time
import json
import sys
from pathlib import Path

g = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(p.read_text())


def emit():
    plan = read(g / "plan.json")
    runs = plan["runs"]
    history = []
    steps = 0
    updates = 0
    episodes = 0
    sps = 0
    for tag in runs:
        out = g / "run" / tag
        metrics = out / "metrics.jsonl"
        if not metrics.exists():
            continue
        base = steps
        last = None
        for line in metrics.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            last = r
            steps = base + r["steps_this_round"]
            history.append(dict(steps=steps, lean=r["lean"], distance=r["episode_distance_mean"]))
        if last is not None:
            r = last
            updates += r["optimizer_updates"]
            episodes += r["episodes"]
            sps = r["transitions_per_second"]
    evals = [
        read(p / "metrics.json")["summary"]
        for p in sorted((g / "results").glob("*"))
        if (p / "metrics.json").exists()
    ]
    scores = [e for e in evals if e["passed"] == e["total"] and e["total"] >= 10]
    best = (
        min(scores, key=lambda e: e["tilt"] + 0.2 * e["yaw"] + e["action_change"] * 12)["name"]
        if scores
        else None
    )
    tag = runs[-1]
    state = plan.get("state", "training")
    if state == "training" and (g / (tag + ".exit")).exists():
        state = "evaluating" if (g / (tag + ".exit")).read_text().strip() == "0" else "failed"
    data = dict(
        state=state,
        run=plan.get("label", tag.upper()),
        steps=steps,
        total=plan["total"],
        updates=updates,
        episodes=episodes,
        sps=sps,
        history=history,
        evals=evals,
        best=plan.get("best", best),
        message=plan.get("message", ""),
    )
    tmp = g / "status.tmp"
    tmp.write_text(json.dumps(data, ensure_ascii=False))
    tmp.replace(g / "status.json")
    return state


if __name__ == "__main__":
    for i in range(10800):
        if emit() in ["done", "failed", "paused"] or "--once" in sys.argv:
            break
        time.sleep(1)
