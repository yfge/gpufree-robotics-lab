#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
test "$(uname -m)" = x86_64
mkdir -p "$task_root"/sysdeps/{lists/partial,cache/archives/partial,debs} "$task_root/sysroot" "$task_root/artifacts"
cat > "$task_root/sysdeps/sources.list" <<'EOF'
deb https://mirrors.tuna.tsinghua.edu.cn/ubuntu/ jammy main universe
deb https://mirrors.tuna.tsinghua.edu.cn/ubuntu/ jammy-updates main universe
deb https://mirrors.tuna.tsinghua.edu.cn/ubuntu/ jammy-security main universe
EOF
task_apt_options=(-o "Dir::Etc::sourcelist=$task_root/sysdeps/sources.list" -o Dir::Etc::sourceparts=- -o "Dir::State::lists=$task_root/sysdeps/lists" -o "Dir::Cache=$task_root/sysdeps/cache")
apt-get "${task_apt_options[@]}" update
cd "$task_root/sysdeps/debs"
task_packages=()
while IFS= read -r package; do task_packages+=("$package"); done < "$task_root/packaging/mesa-packages.lock"
apt-get "${task_apt_options[@]}" download "${task_packages[@]}"
for package in *.deb; do dpkg-deb -x "$package" "$task_root/sysroot"; done
sha256sum ./*.deb > "$task_root/artifacts/mesa-debs.sha256"
LD_LIBRARY_PATH="$task_root/sysroot/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}" python3 -c 'import ctypes; ctypes.CDLL("libOSMesa.so.8"); print("Private OSMesa loader passed")'
