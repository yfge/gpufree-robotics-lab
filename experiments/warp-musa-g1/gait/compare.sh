#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
export DISPLAY="${DISPLAY:-:20}" XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/tmp/runtime-xdg}"
export __GLX_VENDOR_LIBRARY_NAME=mtgpu
exec /usr/bin/ffplay -loglevel error -an -autoexit -loop 0 -x 1280 -y 720 -window_title 'G1 · 原版与续训版对比' "$PWD/G1-compare.mp4"
