#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mkdir -p artifacts build
# Metadata-only check also works during an image build without GPU injection.
python3 - <<'PYVENDOR'
import importlib.metadata as m
assert m.version("torch") == "2.11.0.post1", "Select the inspected GPUFree vendor Torch image"
assert m.version("torch_musa").startswith("2.11.0"), "Vendor torch_musa is required"
PYVENDOR
if [ ! -f sources/mujoco_warp_musa_c/README.md ]; then python3 scripts/fetch_vendor.py; fi
python3 scripts/fetch_model.py
if [ ! -f sysroot/usr/lib/x86_64-linux-gnu/libOSMesa.so.8 ]; then
  if compgen -G "sysdeps/debs/*.deb" > /dev/null; then
    for task_deb in sysdeps/debs/*.deb; do dpkg-deb -x "$task_deb" sysroot; done
  else
    bash scripts/setup_mesa.sh
  fi
fi
python3 scripts/apply_patches.py
python3 -m venv --without-pip --system-site-packages .venv
.venv/bin/python -m pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple --timeout 20 --retries 2 -r requirements.txt
if ! .venv/bin/python -c 'import cv2; assert hasattr(cv2,"ocl")'; then
  .venv/bin/python -m pip install --ignore-installed --no-deps --index-url https://pypi.tuna.tsinghua.edu.cn/simple opencv-python-headless==4.11.0.86
fi
. scripts/env.sh
task_vendor="$GPUFREE_MUSA_LAB/sources/mujoco_warp_musa_c"
task_cpp="$task_vendor/dependencies/mujoco-musa"
task_ax="$task_cpp/dependencies/axinfra"
cmake -S "$task_ax/axinfra/native" -B build/axinfra -DUSE_MUSA=ON -DCMAKE_BUILD_TYPE=Release -DMUSA_MCC_FLAGS=--offload-arch=mp_22
cmake --build build/axinfra --target axinfra --parallel 12
mkdir -p "$task_ax/axinfra/bin"
cp build/axinfra/libaxinfra.so "$task_ax/axinfra/bin/libaxinfra.so.new"
mv -f "$task_ax/axinfra/bin/libaxinfra.so.new" "$task_ax/axinfra/bin/libaxinfra.so"
cmake -S "$task_cpp" -B build/mujoco-musa -DUSE_MUSA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/mujoco-musa --target mujoco_musa_shared --parallel 12
mkdir -p "$task_vendor/mujoco_warp/_src/mujoco_musa/bin"
cp build/mujoco-musa/libmujoco_musa_shared.so "$task_vendor/mujoco_warp/_src/mujoco_musa/bin/libmujoco_musa_shared.so.new"
mv -f "$task_vendor/mujoco_warp/_src/mujoco_musa/bin/libmujoco_musa_shared.so.new" "$task_vendor/mujoco_warp/_src/mujoco_musa/bin/libmujoco_musa_shared.so"
sha256sum "$task_ax/axinfra/bin/libaxinfra.so" "$task_vendor/mujoco_warp/_src/mujoco_musa/bin/libmujoco_musa_shared.so" > artifacts/built-libraries.sha256
python scripts/export_article.py
python scripts/export_article.py --input docs/g1-walking-10s.md
python scripts/export_article.py --input docs/from-scratch.md --videos-manifest docs/round-videos.json --include-source
if [ "${1:-}" = --install-only ]; then exit 0; fi
python -c 'import torch, torch_musa, axinfra as ax, mujoco_warp.musa_api as mjw; mjw.init(); print("GPUFree MUSA backend initialized:",torch.musa.get_device_name(0), ax.get_devices())'
