#!/usr/bin/env python3
"""Apply GPUFree lifecycle, scratch-cache and optional scheduling fixes; native kernels unchanged."""
import difflib
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
target = root / "sources/mujoco_warp_musa_c/dependencies/mujoco-musa/dependencies/axinfra/axinfra/_src/context.py"
original = target.read_text()
before = '''        if self.owner:
            runtime.core.ax_musa_stream_destroy(self.device.context, self.musa_stream)
        else:
            runtime.core.ax_musa_stream_unregister(self.device.context, self.musa_stream)
'''
after = '''        # GPUFree 2026-11-28: external stream cleanup needs its owning context.
        # Match the context guard already used by Graph.__del__ in this module.
        with self.device.context_guard:
            if self.owner:
                runtime.core.ax_musa_stream_destroy(self.device.context, self.musa_stream)
            else:
                runtime.core.ax_musa_stream_unregister(self.device.context, self.musa_stream)
'''
patch_dir = root / "packaging/patches"
patch_dir.mkdir(parents=True, exist_ok=True)
if before in original:
    assert original.count(before) == 1
    changed = original.replace(before, after)
    patch = "".join(difflib.unified_diff(original.splitlines(True), changed.splitlines(True), fromfile="a/axinfra/_src/context.py", tofile="b/axinfra/_src/context.py"))
    (patch_dir / "axinfra-stream-context.patch").write_text(patch)
    target.write_text(changed)
elif after in original:
    changed = original
else:
    raise RuntimeError("Pinned source differs from expected stream cleanup implementation")
(root / "artifacts/patches.json").write_text(json.dumps({"reason":"Observed invalid device context during external stream unregister at process shutdown", "scope":"Python cleanup only; no physics kernel changes", "patched_file":str(target.relative_to(root)),"sha256":hashlib.sha256(changed.encode()).hexdigest()},indent=2))
print("GPUFree stream context patch applied or verified")

cache_target = root / "sources/mujoco_warp_musa_c/mujoco_warp/_src/mujoco_musa/cached_array.py"
cache_original = cache_target.read_text()
cache_before = """  if key not in array_cache or array_cache[key].shape != shape or array_cache[key].dtype != dtype:
"""
cache_after = """  # GPUFree 2026-11-28: ax.array canonicalizes builtin scalar dtypes.
  # Compare canonical types so warmup actually retains scratch allocations.
  from axinfra._src.types import type_to_warp
  dtype = type_to_warp(dtype)
  shape = (shape,) if isinstance(shape, int) else tuple(shape)
  if key not in array_cache or array_cache[key].shape != shape or array_cache[key].dtype != dtype:
"""
if cache_after in cache_original:
    cache_changed = cache_original
elif cache_before in cache_original:
    cache_changed = cache_original.replace(cache_before, cache_after)
    patch = "".join(difflib.unified_diff(cache_original.splitlines(True), cache_changed.splitlines(True), fromfile="a/mujoco_warp/_src/mujoco_musa/cached_array.py", tofile="b/mujoco_warp/_src/mujoco_musa/cached_array.py"))
    (patch_dir/"scratch-cache-dtype.patch").write_text(patch)
    cache_target.write_text(cache_changed)
else:
    raise RuntimeError("Pinned scratch cache source differs from expected implementation")
manifest_path = root/"artifacts/patches.json"
manifest = json.loads(manifest_path.read_text())
manifest["scratch_cache_patch"] = {"reason":"Builtin float/int differ from ax.array's canonical float32/int32, causing allocations on every call and capture failure", "scope":"Scratch allocation reuse; no native physics kernel changes", "patched_file":str(cache_target.relative_to(root)), "sha256":hashlib.sha256(cache_changed.encode()).hexdigest()}
manifest_path.write_text(json.dumps(manifest,indent=2))
print("GPUFree scratch cache dtype patch applied or verified")

solver_target=root/"sources/mujoco_warp_musa_c/mujoco_warp/_src/mujoco_musa/solver.py"
solver_original=solver_target.read_text()
solver_before="""    for _ in range(m.opt.iterations):
      _solver_iteration(m, d, step_size_cost)
"""
solver_after="""    for _ in range(m.opt.iterations):
      _solver_iteration(m, d, step_size_cost)
      # GPUFree 2026-11-28: optional host scheduling after all worlds converge.
      # Native math/tolerances are unchanged. Disable this during graph capture.
      if getattr(m.opt, "gpufree_host_early_exit", GPUFREE_HOST_EARLY_EXIT_DEFAULT) and d.efc.done.numpy().all():
        break
"""
if solver_after in solver_original:
    solver_changed=solver_original
elif solver_original.count(solver_before)==2:
    solver_changed=solver_original.replace(solver_before,solver_after).replace("from math import ceil", "from math import ceil\nimport os\nGPUFREE_HOST_EARLY_EXIT_DEFAULT = os.getenv('GPUFREE_MUSA_HOST_EARLY_EXIT', '0') == '1'")
    (patch_dir/"optional-host-solver-exit.patch").write_text("".join(difflib.unified_diff(solver_original.splitlines(True),solver_changed.splitlines(True),fromfile="a/mujoco_warp/_src/mujoco_musa/solver.py",tofile="b/mujoco_warp/_src/mujoco_musa/solver.py")))
    solver_target.write_text(solver_changed)
else:
    raise RuntimeError("Pinned solver loops differ from expected implementation")
manifest=json.loads(manifest_path.read_text())
manifest["optional_host_solver_exit"]={"scope":"Opt-in host scheduling: stop after all native done flags are true; no native math/tolerance changes; disabled for graph capture", "patched_file":str(solver_target.relative_to(root)), "sha256":hashlib.sha256(solver_changed.encode()).hexdigest()}
manifest_path.write_text(json.dumps(manifest,indent=2))
print("GPUFree optional host solver exit patch applied or verified")
