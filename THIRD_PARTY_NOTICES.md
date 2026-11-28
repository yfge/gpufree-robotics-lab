# Third-party notices

Project scripts and documentation in this public repository are released under
Apache-2.0 (see LICENSE). Generated experiment weights are supplied with their
source and training provenance. Publicly distributed reference weights retain
the license and attribution of their upstream source.

- MooreThreads mujoco_warp_musa_c, mujoco_musa and axInfrastructure: Apache License 2.0. Upstream licenses and notices are retained under sources/. GPUFree modifications carry dated comments and separate patches.
- Unitree G1 from Google DeepMind MuJoCo Menagerie: Unitree Robotics BSD-style 3-clause license. Copyright and license are retained in reference/sources/menagerie/unitree_g1/LICENSE. No endorsement by Unitree or Moore Threads is claimed.
- Google DeepMind MuJoCo Playground: the separately locked G1 locomotion XML, reference ONNX actor and reference implementation are covered by its Apache-2.0 license. `scripts/fetch_g1_reference.py` retains the upstream LICENSE next to downloaded files; `packaging/playground-g1.lock.json` records their source and hashes. Reference actor inference is identified separately from locally trained PPO residual weights.
- Private Ubuntu Mesa, LLVM and Z3 packages: original .deb files and extracted copyright notices are retained under sysdeps/debs and sysroot/usr/share/doc. Refer to each package for its license.
- Python dependencies and vendor Torch/MUSA retain their upstream licenses. The existing GPUFree base image supplies the SDK and Torch; the full SDK and Torch installation are not redistributed in this archive.
