#!/usr/bin/env python3
"""Read-only hardware/container inventory. Does not export credentials or env."""
import argparse
import datetime as dt
import glob
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess


def command(args, timeout=20):
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return {"command": args, "exit_code": r.returncode,
                "stdout": r.stdout[-24000:], "stderr": r.stderr[-4000:]}
    except Exception as e:
        return {"command": args, "error": str(e)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {"checked_at": dt.datetime.now(dt.timezone.utc).isoformat(),
              "platform": platform.platform(), "python": platform.python_version(),
              "uid": os.getuid(), "cpu_affinity": len(os.sched_getaffinity(0)),
              "devices": {}, "packages": {}, "commands": {}, "files": {}}
    for pattern in ("/dev/dri/*", "/dev/mt*", "/dev/musa*", "/dev/infiniband/*"):
        for path in glob.glob(pattern):
            s = os.stat(path)
            report["devices"][path] = {"mode": oct(s.st_mode), "read": os.access(path, os.R_OK),
                                      "write": os.access(path, os.W_OK)}
    for pkg in ("torch", "torch_musa", "numpy", "mujoco", "mujoco-warp", "warp-lang",
                "gymnasium", "stable-baselines3", "tensorboard", "jupyter-server-proxy",
                "jax", "jaxlib", "reaf-sim"):
        try:
            report["packages"][pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            report["packages"][pkg] = None
    cmds = {"gpu": ["mthreads-gmi"], "compiler": ["mcc", "--version"],
            "musa_info": ["musaInfo"], "disk": ["df", "-h", "/", "/root/gpufree-data"],
            "mount": ["findmnt", "-T", "/root/gpufree-data", "-o", "TARGET,FSTYPE,OPTIONS"],
            "egl": ["eglinfo", "-B"], "glx": ["glxinfo", "-B"],
            "libraries": ["sh", "-c", "ldconfig -p | sed -n '/libEGL\\|libGLX\\|OSMesa\\|libmusa/p'"],
            "services": ["ps", "-eo", "pid,comm"],
            "pci": ["sh", "-c", "lspci -nn | sed -n '/Moore Threads/p'"],
            "firmware": ["sh", "-c", "mthreads-gmi -q | sed -n '/Driver Version\\|Product Name\\|DeviceType\\|MTBios Version/p'"],
            "torch_device": ["python3", "-c", "import torch, torch_musa; print(torch.__version__, torch_musa.__version__); print(torch.musa.is_available()); print(torch.musa.get_device_name(0))"]}
    for name, cmd in cmds.items():
        if shutil.which(cmd[0]):
            report["commands"][name] = command(cmd)
        else:
            report["commands"][name] = {"available": False}
    for path in ("/proc/self/status", "/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/memory.max",
                 "/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "/sys/fs/cgroup/cpu/cpu.cfs_period_us",
                 "/usr/local/musa/version.json", "/usr/local/musa/version.txt"):
        if Path(path).is_file():
            text = Path(path).read_text(errors="replace")
            if path == "/proc/self/status":
                text = "\n".join(x for x in text.splitlines() if x.startswith(("Uid:", "Gid:", "Cap", "NoNewPrivs:", "Seccomp:", "Cpus_allowed_list:")))
            report["files"][path] = text
    report["display"] = {k: os.getenv(k) for k in ("DISPLAY", "MUJOCO_GL", "LIBGL_ALWAYS_SOFTWARE")}
    report["firmware"] = {"status": "see commands.firmware", "evidence": "read-only mthreads-gmi -q; no host changes"}
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
