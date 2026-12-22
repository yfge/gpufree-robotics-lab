#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
source ./env.sh
export DISPLAY="${DISPLAY:-:20}" XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/tmp/runtime-xdg}"
export LD_LIBRARY_PATH="$GPUFREE_BACKEND_ROOT/.venv/lib/python3.10/site-packages/PyQt5/Qt5/lib:$LD_LIBRARY_PATH"
export __GLX_VENDOR_LIBRARY_NAME=mtgpu QT_XCB_GL_INTEGRATION=xcb_glx
export LANG=zh_CN.UTF-8
ulimit -c 0
# 训练面板
exec python -u demo/train_view.py "$@" >>logs/train-view.log 2>&1
