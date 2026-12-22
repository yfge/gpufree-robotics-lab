"""用 Python 3 标准库复核 G1-gait-code.tar.gz 中保存的实验记录，不执行包内代码。

python3 summarize.py G1-gait-code.tar.gz --check
python3 summarize.py 解压目录/gait --write
省略选项时将 JSON 写到标准输出。只汇总归档记录，不重新运行仿真或重算逐帧运动学。
"""
import argparse
import hashlib
import json
import math
import tarfile
from pathlib import Path, PurePosixPath
from statistics import mean

OUTPUT = Path(__file__).with_name("summary.json")
FIELDS = {
    "lean": "backward_deg", "forward_lean": "forward_deg", "pitch_abs": "abs_pitch_deg",
    "roll": "abs_roll_deg", "distance": "forward_m", "drift": "abs_final_y_m",
    "foot_gap": "foot_separation_m", "alternations": "foot_alternations",
    "foot_slide": "near_ground_foot_speed_m_s",
}
CRITERIA = {"duration_s": 10, "minimum_distance_m": 1, "minimum_foot_alternations": 6,
            "minimum_pelvis_height_m": 0.45, "minimum_upright": 0.7}


def require(ok, context):
    if not ok:
        raise ValueError("记录不一致：" + context)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pick(data, *keys):
    return {key: data[key] for key in keys}


class Evidence:
    """只读需要的文件，不解包、不反序列化权重。早期包末尾有同名自指硬链接。"""

    def __init__(self, source):
        self.root = self.files = None
        self.used = {}
        if source.is_dir():
            self.root = source / "gait" if (source / "gait/delivery").is_dir() else source
            return
        self.files = {}
        with tarfile.open(source, "r|gz") as archive:
            for item in archive:
                path = PurePosixPath(item.name)
                if not item.isfile() or path.parts[:1] != ("gait",) or ".." in path.parts:
                    continue
                name = str(path.relative_to("gait"))
                if name not in self.files and (name.endswith((".json", ".jsonl")) or
                                               name in {"delivery/policy.pt", "delivery/reloaded-trajectories.npz"}):
                    self.files[name] = archive.extractfile(item).read()

    def unique(self, pattern):
        if self.root:
            names = [str(p.relative_to(self.root)) for p in self.root.glob(pattern) if p.is_file()]
        else:
            names = [p for p in self.files if PurePosixPath(p).match(pattern)]
        require(len(names) == 1, pattern)
        return names[0]

    def read(self, name):
        data = (self.root / name).read_bytes() if self.root else self.files[name]
        self.used[name] = sha(data)
        return data

    def json(self, name):
        return json.loads(self.read(name))


def averages(rows):
    return {label: round(mean(r[field] for r in rows), 7) for field, label in FIELDS.items()}


def batch(src, folder, size):
    """分母包含每个环境的首回合，跌倒后立即截断。逐项比对三份来源。"""
    metrics = src.json(folder + "/metrics.json")
    records = src.json(folder + "/reloaded-evaluation.json")
    audit = src.json(folder + "/reloaded-trajectory-audit.json")
    rows, summary = metrics["rows"], metrics["summary"]
    require(len(rows) == len(records) == len(audit["episodes"]) == size ==
            summary["total"] == audit["requested"] and audit["criteria"] == CRITERIA, folder)
    failures = []
    for i, (row, e, a) in enumerate(zip(rows, records, audit["episodes"])):
        tag = f"{folder} environment {i}"
        require(e["environment"] == a["environment"] == i and row["steps"] == e["steps"]
                and 0 < e["steps"] <= 500 and math.isclose(e["seconds"], .02 * e["steps"]), tag)
        require(a["no_reset_in_first_episode"] and a["finite"] and
                a["physical_clock_max_error_s"] < .001 and a["quaternion_norm_max_error"] < .001, tag)
        require(row["distance"] == a["forward_distance_m"] == e["forward_distance_m"] and
                row["alternations"] == a["foot_alternations"] == e["foot_alternations"], tag)
        require(math.isclose(row["pitch_abs"], row["lean"] + row["forward_lean"], abs_tol=1e-8), tag)
        passed = (e["steps"] == 500 and not e["fell"] and row["distance"] >= 1 and
                  row["alternations"] >= 6 and a["minimum_pelvis_height_m"] > .45 and
                  a["minimum_upright"] > .7)
        require(passed == row["passed"] == e["walking_10s_passed"] == a["passed"], tag)
        if not passed:
            failures.append({**pick(e, "environment", "steps", "fell", "foot_alternations"),
                             "forward_m": round(row["distance"], 5)})
    passed = size - len(failures)
    require(passed == summary["passed"] == audit["passed"], folder)
    for field in FIELDS:
        require(math.isclose(mean(row[field] for row in rows), summary[field], abs_tol=1e-8), folder + "/" + field)
    return rows, {"passed": passed, "total": size, "failures": failures}


def training(src, folder, device, adapter):
    args = src.json(folder + "/arguments.json")
    result = src.json(folder + "/result.json")
    lineage = src.json(folder + "/lineage.json")
    progress = src.json(folder + "/progress.json")
    history = [json.loads(line) for line in src.read(folder + "/metrics.jsonl").splitlines() if line]
    require(src.json(folder + "/device.json") == device, folder + "/device")
    require(result["complete"] and result["parameters_changed"] and not args["eval_only"] and
            result["after_sha256"] != result["before_sha256"] == lineage["round_start_sha256"] and
            lineage == result["random_init_lineage"], folder + "/lineage")
    require(progress == history[-1] and result["steps_this_round"] == args["steps"] ==
            progress["steps_this_round"] and progress["steps_total"] == result["steps_total"] and
            progress["optimizer_updates"] == result["optimizer_updates_this_round"] > 0, folder)
    stride = args["worlds"] * args["rollout"]
    require(len(history) * stride == args["steps"] and result["cpu_mj_step_calls"] == 0 and
            all(row["steps_this_round"] == stride * i and row["cpu_mj_step_calls"] == 0 and
                row["gradient_devices"] == result["gradient_devices"] == device["policy_devices"]
                for i, row in enumerate(history, 1)), folder + "/metrics")
    return {
        **pick(args, "seed", "worlds", "steps", "rollout", "batch", "epochs", "lr", "entropy", "reset_logstd"),
        "parent": PurePosixPath(args["resume"]).name,
        "parent_checkpoint_sha256": lineage["parent_file_sha256"],
        "start_policy_sha256": result["before_sha256"],
        "training_adapter_sha256": sha(src.read(adapter)) if adapter else None,
        "optimizer_updates": progress["optimizer_updates"], "training_s": round(result["training_seconds"], 3),
        "policy_sha256": result["after_sha256"], "actor_sha256": progress["actor_sha"],
        "lineage_steps": result["steps_total"],
    }


def summarize(src):
    manifest = src.json("delivery/manifest.json")
    device = src.json("run/r17/device.json")
    require(device["state_device"] == manifest["env_device"] == "musa:0" and
            device["policy_devices"] == [manifest["actor_device"]] and
            device["physics_substeps"] * device["physics_timestep"] == .02, "device")
    require(sha(src.read("delivery/policy.pt")) == manifest["checkpoint_sha256"] and
            sha(src.read("delivery/adapter.json")) == manifest["adapter_sha256"] ==
            sha(src.read("code17/stable0.json")), "delivery")
    runs = {label: training(src, "run/" + label, device, adapter) for label, adapter in
            [("r15", None), ("r16", "code16/adapter.json"), ("r17", "code17/adapter.json")]}
    first, second, final = runs.values()
    base_steps = first["lineage_steps"] - first["steps"]
    inherited = final["lineage_steps"] - base_steps - final["steps"]
    require(first["parent_checkpoint_sha256"] == second["parent_checkpoint_sha256"] and
            first["start_policy_sha256"] == second["start_policy_sha256"] and
            base_steps == second["lineage_steps"] - second["steps"] and
            final["parent"] == f"step-{inherited:08d}.pt" and 0 < inherited <= second["steps"], "R14/R16/R17")
    require(final["lineage_steps"] == manifest["steps"] and manifest["version"] == "R20" and
            final["actor_sha256"] == manifest["actor_sha256"] and
            final["policy_sha256"] == manifest["policy_sha256"], "R17/R20")

    paired = {"R14": [], "R20": []}
    paired_batches, extended = [], {}
    same_keys = ("backend", "env_device", "actor_device", "actor_sha256", "adapter_sha256", "policy_sha256", "steps")
    for suffix in "ABCD":
        name = "results/R20-" + suffix
        meta = src.json(name + "/device.json")
        require(pick(meta, *same_keys) == pick(manifest, *same_keys) and
                meta["checkpoint_sha256"] == manifest["source_checkpoint_sha256"], name + "/device")
        if suffix in "AB":
            original = "results/00-r14" if suffix == "A" else "reference-2"
            for version, folder in [("R14", original), ("R20", name)]:
                rows, _ = batch(src, folder, 10)
                paired[version].extend(rows)
            paired_batches.append({"seed": meta["seed"], "R14": original, "R20": name})
        else:
            _, result = batch(src, name, 100)
            extended["R20-" + suffix] = {"seed": meta["seed"], "used_for_selection": suffix == "C", **result}

    # 打包后的复测及额外续训均不并入 A/B 或 C/D。
    retest = src.unique("retests/*/device.json").rsplit("/", 1)[0]
    check = src.json(retest + "/device.json")
    require(pick(check, *same_keys, "checkpoint_sha256") == pick(manifest, *same_keys, "checkpoint_sha256"),
            "retest")
    check_rows, check_result = batch(src, retest, 10)
    extra_dir = src.unique("retrains/*/run/extra/result.json").split("/run/")[0]
    extra = training(src, extra_dir + "/run/extra", device, "delivery/adapter.json")
    folder = extra_dir + "/results/extra"
    meta = src.json(folder + "/device.json")
    require(meta["adapter_sha256"] == manifest["adapter_sha256"] and
            extra["parent_checkpoint_sha256"] == manifest["checkpoint_sha256"] and
            extra["lineage_steps"] == meta["steps"] == manifest["steps"] + extra["steps"] and
            pick(meta, "actor_sha256", "policy_sha256") == pick(extra, "actor_sha256", "policy_sha256"),
            "retrain")
    _, extra_result = batch(src, folder, 10)
    for file in ("reloaded-evaluation.json", "reloaded-trajectory-audit.json"):
        require(src.json("delivery/" + file) == src.json("results/R20-A/" + file), file)
    recording = sha(src.read("delivery/reloaded-trajectories.npz"))
    return {
        "scope": "S4000 平地仿真，每个环境仅取首回合。复核归档统计和审计记录，未重跑物理仿真。",
        "paired": {
            "batches": paired_batches,
            "seed_source": "R20 的 device.json。两批 R14 的对应关系据归档说明，未附独立设备和种子文件。",
            "mean_definition": "各回合等权。俯仰取 torso_link 前轴相对水平面的仰角。逐帧计算后仰 max(俯仰, 0) 和前倾 max(-俯仰, 0)，再求均值。近地脚速取连续两帧脚点均低于 1 cm 时的水平速度。",
            **{key: {"passed": sum(row["passed"] for row in rows), "total": len(rows), "mean": averages(rows)}
               for key, rows in paired.items()},
        },
        "extended": extended,
        "criteria": {**CRITERIA, "control_steps": 500, "no_fall": True},
        "runtime": {**device, "backend": manifest["backend"], "gradient_devices": device["policy_devices"],
                    "training_cpu_mj_step_calls": 0},
        "ppo": {
            "rounds": runs, "sampled_steps": sum(r["steps"] for r in runs.values()),
            "updates": sum(r["optimizer_updates"] for r in runs.values()),
            "selected_lineage": {"r14": base_steps, "r16": inherited, "r17": final["steps"]},
        },
        "R20": {
            **pick(manifest, "source_checkpoint_sha256", "checkpoint_sha256", "policy_sha256",
                   "actor_sha256", "adapter_sha256"),
            "adapter_parameters": len(src.json("delivery/adapter.json")["p"]),
            "replay_npz_sha256": recording,
            "packaged_retest": {"seed": check["seed"], **check_result, "forward_m": averages(check_rows)["forward_m"]},
        },
        "one_click_retrain": {"selected": False, "training": extra, "eval_seed": meta["seed"],
                              "checkpoint_sha256": meta["checkpoint_sha256"], **extra_result},
        "provenance": {
            "root": "gait/",
            "source": "results/*、reference-2、run/r*、code16、code17、delivery、retests/*、retrains/*",
            "files_read": len(src.used),
            "sha256_sorted_input_manifest": sha(json.dumps(src.used, sort_keys=True).encode()),
            "hash_scope": "直接校验交付权重、适配器和回放文件。中间检查点及网络参数摘要来自训练和评估记录。",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="G1-gait-code.tar.gz、解压目录或其 gait 子目录")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--check", action="store_true", help="与同目录的 summary.json 逐项比对")
    options.add_argument("--write", action="store_true", help="重新生成同目录的 summary.json")
    args = parser.parse_args()
    try:
        result = summarize(Evidence(args.source))
        content = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        if args.check:
            require(result == json.loads(OUTPUT.read_text(encoding="utf-8")), OUTPUT.name)
            print(f"OK: {OUTPUT.name} ({result['provenance']['files_read']} inputs)")
        elif args.write:
            OUTPUT.write_text(content, encoding="utf-8")
        else:
            print(content, end="")
    except (ValueError, OSError, KeyError, TypeError, tarfile.TarError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
