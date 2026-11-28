# GPUFree Robotics Lab：项目源码全文

本附录逐文件展示项目脚本、笔记本、构建配置、补丁和依赖锁。固定的 MooreThreads/axInfra 原生源码与 G1 模型另随完整源码包提供；厂商 SDK/Torch 仍由匹配的 GPUFree 基础镜像提供。

## Browser_Lab.ipynb

SHA256：`f309dbaba86467dd0e6798d93108b0dd858bfebe99e62285a6f47c82d3a87a2d`

<details>
<summary>展开完整源码</summary>

```json
{
  "cells": [
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "# GPUFree · 国产 GPU 机器人实验室\n",
        "\n",
        "选择 **运行 → 运行所有单元格**，即可从随机权重开始验证 G1 原生 MUSA 物理与 PPO 更新。默认 `quick` 模式是短训练，只验证流程；它不表示学会行走或平衡。完整训练请改成 `full`，会明显更久。\n",
        "\n",
        "S4000 承担物理和策略训练；CPU 承担 Python 调度、NumPy 接口与 Mesa 渲染。原始 779 项测试仍有 2 项盒体边碰撞失败、1 项跳过，详见失败记录。每次运行创建新目录。\n"
      ]
    },
    {
      "cell_type": "code",
      "metadata": {},
      "source": [
        "from pathlib import Path\n",
        "import datetime, json, os, shlex, subprocess\n",
        "from IPython.display import display, Video, HTML\n",
        "ROOT = Path(os.environ.get(\"GPUFREE_MUSA_LAB\", Path.cwd())).resolve()\n",
        "assert (ROOT / \"scripts/env.sh\").is_file(), \"请从实验目录打开笔记本\"\n",
        "(ROOT / \"artifacts\").resolve().mkdir(parents=True,exist_ok=True)\n",
        "MODE = \"quick\"  # 改为 \"full\" 可执行 131072 次采样的完整训练\n",
        "STEPS = 4096 if MODE == \"quick\" else 131072\nG1_WORLDS = 8 if MODE == \"quick\" else 32\nG1_EPOCHS = 4 if MODE == \"quick\" else 10\n",
        "RUN = datetime.datetime.now().strftime(\"%Y%m%d-%H%M%S-%f\")\n",
        "if not (ROOT / \".venv/bin/python\").exists():\n",
        "    subprocess.run([\"bash\",\"scripts/build_vendor.sh\"],cwd=ROOT,check=True)\n",
        "def run(script,*args):\n",
        "    command = \". scripts/env.sh && python -u \" + shlex.join([script,*map(str,args)])\n",
        "    subprocess.run([\"bash\",\"-c\",command],cwd=ROOT,check=True)\n",
        "print(\"GPUFree 新实验：\",RUN,\"模式：\",MODE,\"训练采样：\",STEPS)\n"
      ],
      "execution_count": null,
      "outputs": []
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## 1. 检查本次 Pod 与固定模型\n",
        "\n",
        "设备不可见或缺少 MUSA 时后续验证会明确失败。不会将 CPU 回退显示为 GPU 物理。\n"
      ]
    },
    {
      "cell_type": "code",
      "metadata": {},
      "source": [
        "run(\"scripts/doctor.py\",\"--out\",f\"artifacts/notebook-{RUN}/preflight.json\")\n",
        "run(\"scripts/verify_model.py\")\n"
      ],
      "execution_count": null,
      "outputs": []
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## 2. G1 接触物理与 CPU 数值对照\n",
        "\n",
        "8 个并行世界、128 个物理步。保留轨迹、接触数量与第一步误差；这是仿真检查。\n"
      ]
    },
    {
      "cell_type": "code",
      "metadata": {},
      "source": [
        "G1_SMOKE=f\"artifacts/notebook-{RUN}/g1-smoke\"\n",
        "run(\"scripts/native_smoke.py\",\"--scene\",\"g1\",\"--worlds\",8,\"--steps\",128,\"--out\",G1_SMOKE)\n"
      ],
      "execution_count": null,
      "outputs": []
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## 3. 从随机权重训练 G1\n",
        "\n",
        "原生 MUSA 物理与 MUSA 策略，29 个控制量；默认使用直接步进；图压力路径存在未解决错误。短训练通常会摔倒，完整训练也需按评估结果判断，不能凭参数更新宣布学会行走。\n"
      ]
    },
    {
      "cell_type": "code",
      "metadata": {},
      "source": [
        "G1_RUN=f\"artifacts/g1-native-notebook-{RUN}\"\n",
        "run(\"scripts/native_train.py\",\"--task\",\"g1\",\"--worlds\",G1_WORLDS,\"--steps\",STEPS,\"--epochs\",G1_EPOCHS,\"--out\",G1_RUN)\n",
        "g1=json.loads((ROOT/G1_RUN/\"result.json\").read_text())\n",
        "assert g1[\"parameters_changed\"] and g1[\"audited_cpu_mj_step_calls\"]==0\n",
        "print(\"GPUFree G1 真实优化已完成；稳定行走尚未验收。\")\n",
        "display(Video(str(ROOT/G1_RUN/\"after.mp4\"),embed=True,width=900))\n"
      ],
      "execution_count": null,
      "outputs": []
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## 4. 倒立摆：验证可学习的最小任务\n",
        "\n",
        "仍从随机权重开始，不加载预训练控制器。完整训练评估 10 个回合、每回合上限 1000 步；快速模式仅验证采样与反向传播。\n"
      ]
    },
    {
      "cell_type": "code",
      "metadata": {},
      "source": [
        "BALANCE_RUN=f\"artifacts/pendulum-native-notebook-{RUN}\"\n",
        "run(\"scripts/native_train.py\",\"--task\",\"pendulum\",\"--seed\",43,\"--worlds\",16,\"--steps\",STEPS,\"--host-early-stop\",\"--out\",BALANCE_RUN)\n",
        "balance=json.loads((ROOT/BALANCE_RUN/\"result.json\").read_text())\n",
        "assert balance[\"parameters_changed\"] and balance[\"audited_cpu_mj_step_calls\"]==0\n",
        "print(\"固定种子评估回合长度：\",balance[\"trained_lengths\"])\n",
        "display(Video(str(ROOT/BALANCE_RUN/\"before.mp4\"),embed=True,width=900))\n",
        "display(Video(str(ROOT/BALANCE_RUN/\"after.mp4\"),embed=True,width=900))\n"
      ],
      "execution_count": null,
      "outputs": []
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## 5. 打开本轮浏览器曲线\n",
        "\n",
        "每次训练保留独立代码快照、参数、原始曲线、TensorBoard、策略权重、视频和轨迹。原生物理实测吞吐请参考技术文章；纯物理吞吐不等于训练速度。\n"
      ]
    },
    {
      "cell_type": "code",
      "metadata": {},
      "source": [
        "run(\"scripts/dashboard.py\")\n",
        "from urllib.parse import quote\n",
        "public = os.environ.get(\"GPUFREE_BROWSER_PATH\")\n",
        "if not public and ROOT.is_relative_to(Path(\"/root\")): public = str(ROOT.relative_to(\"/root\"))\n",
        "if public: display(HTML(f'<a target=\"_blank\" href=\"/files/{quote(public,safe=\"/\")}/web/index.html\">打开 GPUFree 机器人实验室</a>'))\n",
        "else: print(\"请在 Jupyter 文件目录打开 web/index.html\")\n",
        "print(\"本轮数据：\",G1_RUN,BALANCE_RUN)\n"
      ],
      "execution_count": null,
      "outputs": []
    }
  ],
  "metadata": {
    "kernelspec": {
      "display_name": "Python 3",
      "language": "python",
      "name": "python3"
    },
    "language_info": {
      "name": "python",
      "version": "3.10.12"
    }
  },
  "nbformat": 4,
  "nbformat_minor": 5
}
```

</details>

## G1_From_Scratch.ipynb

SHA256：`6830be9aaa5df1d07c433a0e1e2893773c7da6c98d6b28285d47d45c3140fb82`

<details>
<summary>展开完整源码</summary>

```json
{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# GPUFree · G1 从随机权重训练\n\n从全新随机网络开始，不下载或加载官方 actor。`full` 按保留的课程依次执行 CPU 物理采样 / S4000 策略训练，再做原生 MUSA 物理中的真实 PPO 更新和独立重载验收。完整过程比 quick 更长；每次使用新的目录。\n\n验收固定为十回合各连续十秒、无跌倒、前进至少一米、双脚交替至少六次；未通过时保留失败，不能把流程执行完成算作学会行走。请先按 README 构建匹配的 GPUFree 环境。"
   ],
   "id": "scratch-intro"
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "from pathlib import Path\nimport datetime,json,os,shlex,subprocess\nfrom IPython.display import display,Video,HTML\nROOT=Path(os.environ.get(\"GPUFREE_MUSA_LAB\",Path.cwd())).resolve()\nassert (ROOT/\".venv/bin/python\").exists(),\"请先完成 README 的构建\"\nMODE=\"full\"  # quick 只验证真实短训练路径，不代表学会步态\nPREFIX=\"g1-scratch-notebook-\"+datetime.datetime.now().strftime(\"%Y%m%d-%H%M%S-%f\")\ndef run(script,*args):\n    command=\". scripts/env.sh && python -u \"+shlex.join([script,*map(str,args)])\n    subprocess.run([\"bash\",\"-c\",command],cwd=ROOT,check=True)\nprint(\"GPUFree 新实验：\",PREFIX,\"模式：\",MODE)"
   ],
   "id": "scratch-setup"
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. 真实训练与独立验收\n\n此单元格会持续运行。可在同一 GPUFree Pod 的新浏览器标签打开 `web/walking.html` 查看实际曲线。记录源代码、依赖、种子、CPU/GPU 分工和各级检查点哈希；权重来源最终核对到最初的随机网络。"
   ],
   "id": "scratch-training-note"
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "run(\"scripts/run_g1_scratch.py\",\"--mode\",MODE,\"--prefix\",PREFIX)\nrecord=json.loads((ROOT/\"artifacts\"/(PREFIX+\"-pipeline\")/\"pipeline.json\").read_text())\nprint(\"训练流程完成：\",record[\"complete\"],\"十秒行走验收：\",record[\"walking_accepted\"])\nif not record[\"walking_accepted\"]:print(\"本轮未达标，全部失败与轨迹已保留；quick 模式不用于宣称学会行走。\")"
   ],
   "id": "scratch-training"
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. 查看本次结果\n\n视频来自本次保存权重的原生 MUSA 重载评估，按真实仿真时间一倍速播放。看板同时标明随机初始策略的 CPU 轨迹与原生 MUSA 验收轨迹，避免混淆物理后端。"
   ],
   "id": "scratch-result-note"
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "evaluation=ROOT/record[\"evaluation_run\"]\ndisplay(Video(str(evaluation/\"reloaded.mp4\"),embed=True,width=960))\nfrom urllib.parse import quote\npublic=os.environ.get(\"GPUFREE_BROWSER_PATH\")\nif not public and ROOT.is_relative_to(Path(\"/root\")):public=str(ROOT.relative_to(\"/root\"))\npage=Path(record[\"training_run\"]).name+\".html\"\nif public:display(HTML(f'<a target=\"_blank\" href=\"/files/{quote(public,safe=\"/\")}/web/{page}\">打开 GPUFree 本轮训练看板</a>'))\nprint(\"完整记录：\",record[\"training_run\"],record[\"evaluation_run\"])"
   ],
   "id": "scratch-result"
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python",
   "version": "3.10.12"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
```

</details>

## G1_Walking.ipynb

SHA256：`7c54226290ab0c8dc96c09f1f4871af3b094275ce03216a3f198992167076626`

<details>
<summary>展开完整源码</summary>

```json
{
  "cells": [
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "# GPUFree · G1 连续十秒行走\n",
        "\n",
        "此入口执行原生 MUSA 物理上的真实 PPO 残差微调。官方预训练策略作为冻结的基控制器；新残差网络在 S4000 上优化。训练前后都评估十个回合，不能据此声称从随机权重学会步态。\n",
        "\n",
        "先完成 README 中的基础构建。每次运行保留独立目录、源码、参数、曲线、权重和轨迹。"
      ]
    },
    {
      "cell_type": "code",
      "metadata": {},
      "source": [
        "from pathlib import Path\n",
        "import datetime, json, os, shlex, subprocess\n",
        "from IPython.display import display, Video, HTML\n",
        "ROOT=Path(os.environ.get(\"GPUFREE_MUSA_LAB\",Path.cwd())).resolve()\n",
        "assert (ROOT/\".venv/bin/python\").exists(),\"请先完成 README 中的构建\"\n",
        "RUN=datetime.datetime.now().strftime(\"%Y%m%d-%H%M%S-%f\")\n",
        "MODE=\"full\"  # quick 也会真实优化，采样量更少\n",
        "STEPS=131072 if MODE==\"full\" else 16384\n",
        "WORLDS=128 if MODE==\"full\" else 16\n",
        "def run(script,*args):\n",
        "    command=\". scripts/env.sh && python -u \"+shlex.join([script,*map(str,args)])\n",
        "    subprocess.run([\"bash\",\"-c\",command],cwd=ROOT,check=True)\n",
        "print(\"GPUFree G1 行走实验：\",RUN)\n"
      ],
      "execution_count": null,
      "outputs": []
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## 1. 校验官方模型、基策略与依赖\n",
        "\n",
        "新增依赖使用独立环境，不替换 GPUFree 厂商 Torch。"
      ]
    },
    {
      "cell_type": "code",
      "metadata": {},
      "source": [
        "subprocess.run([str(ROOT/\".venv/bin/python\"),\"-m\",\"pip\",\"install\",\"--no-deps\",\"-r\",\"packaging/requirements-g1.txt\"],cwd=ROOT,check=True)\n",
        "run(\"scripts/fetch_g1_reference.py\")\n",
        "run(\"scripts/verify_model.py\")\n",
        "run(\"scripts/doctor.py\",\"--out\",f\"artifacts/g1-walking-preflight-{RUN}.json\")\n"
      ],
      "execution_count": null,
      "outputs": []
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## 2. 先验证 MUSA 环境与观测对照"
      ]
    },
    {
      "cell_type": "code",
      "metadata": {},
      "source": [
        "run(\"scripts/g1_locomotion_train.py\",\"--check\",\"--worlds\",4,\"--out\",f\"artifacts/g1-walking-check-{RUN}\")\n"
      ],
      "execution_count": null,
      "outputs": []
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## 3. 真实 PPO 微调\n",
        "\n",
        "这里会先独立评估初始策略，再采样、更新参数、保存新权重，最后重新评估并渲染轨迹。请等待脚本结束。"
      ]
    },
    {
      "cell_type": "code",
      "metadata": {},
      "source": [
        "OUT=f\"artifacts/g1-walking-notebook-{RUN}\"\n",
        "run(\"scripts/g1_locomotion_train.py\",\"--mode\",\"fine-tune\",\"--worlds\",WORLDS,\"--steps\",STEPS,\"--seed\",123,\"--out\",OUT)\n",
        "result=json.loads((ROOT/OUT/\"result.json\").read_text())\n",
        "assert result[\"parameters_changed\"] and result[\"cpu_mj_step_calls\"]==0\n",
        "print(\"十秒行走通过：\",result[\"walking_10s_episodes_passed\"],\"/\",result[\"evaluation_episodes\"])\n",
        "print(\"训练方式：\",result[\"training_type\"])\n"
      ],
      "execution_count": null,
      "outputs": []
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## 4. 看本次训练后的十秒评估与曲线"
      ]
    },
    {
      "cell_type": "code",
      "metadata": {},
      "source": [
        "display(Video(str(ROOT/OUT/\"after.mp4\"),embed=True,width=960))\n",
        "run(\"scripts/g1_walking_dashboard.py\",\"--run\",OUT)\n",
        "from urllib.parse import quote\n",
        "public=os.environ.get(\"GPUFREE_BROWSER_PATH\")\n",
        "if not public and ROOT.is_relative_to(Path(\"/root\")): public=str(ROOT.relative_to(\"/root\"))\n",
        "if public: display(HTML(f'<a target=\"_blank\" href=\"/files/{quote(public,safe=\"/\")}/web/walking.html\">打开 GPUFree 十秒行走看板</a>'))\n",
        "else: print(\"请在 Jupyter 文件目录打开 web/walking.html\")\n"
      ],
      "execution_count": null,
      "outputs": []
    }
  ],
  "metadata": {
    "kernelspec": {
      "display_name": "Python 3",
      "language": "python",
      "name": "python3"
    },
    "language_info": {
      "name": "python",
      "version": "3.10.12"
    }
  },
  "nbformat": 4,
  "nbformat_minor": 5
}
```

</details>

## packaging/Dockerfile.experimental

SHA256：`d868bcb7afae5dcf8bb6f97d1dfc453288b7d759b3c7e540d9b80389e1dae2ed`

<details>
<summary>展开完整源码</summary>

```text
# Template only. No image build or fresh-Pod acceptance has been performed.
# Supply the inspected GPUFree MUSA base image by immutable registry digest.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
USER root
WORKDIR /opt/gpufree-g1-musa
COPY . /opt/gpufree-g1-musa/
RUN bash scripts/build_vendor.sh --install-only \
    && mv artifacts build-evidence \
    && ln -s /root/gpufree-data/g1-musa-runs artifacts \
    && ln -s /opt/gpufree-g1-musa /root/GPUFree_Robotics_Lab
ENV GPUFREE_MUSA_LAB=/opt/gpufree-g1-musa \
    GPUFREE_BROWSER_PATH=GPUFree_Robotics_Lab \
    GPUFREE_NOTEBOOK_URL=/lab/tree/GPUFree_Robotics_Lab/Browser_Lab.ipynb
# Preserve base image Jupyter/SSH/supervisor entrypoint and command.
# The notebook creates its isolated run directory after the data volume mounts.
```

</details>

## packaging/mesa-packages.lock

SHA256：`3cdb8eb28eec9d7ad790ec94bbcc02f471117628aa8c2f534b7044ad18278942`

<details>
<summary>展开完整源码</summary>

```text
libosmesa6=23.2.1-1ubuntu3.1~22.04.4
libglapi-mesa=23.2.1-1ubuntu3.1~22.04.4
libllvm15=1:15.0.7-0ubuntu0.22.04.3
libz3-4=4.8.12-1
```

</details>

## packaging/model.lock.json

SHA256：`d3a483425c2d4f92dd87e9d5a35de1189c202cfcf9dc46eb89f0f24342e8d943`

<details>
<summary>展开完整源码</summary>

```json
{
  "repository": "https://github.com/google-deepmind/mujoco_menagerie",
  "revision": "79a68d43c43bf2a2b281495be4c0fe7759506db2",
  "files": [
    {
      "path": "unitree_g1/CHANGELOG.md",
      "git_blob": "9948221a399b015c3ece4d7ee0061792a60161d2",
      "sha256": "6988f6caccbc0152af5136a8a2aaf5bb5bd84fea3293661202162f2f8aa92408",
      "bytes": 1330
    },
    {
      "path": "unitree_g1/LICENSE",
      "git_blob": "62637c8d1416c57ef1aafdf0d4867502e96b9164",
      "sha256": "98335465f43a20b5850e4651db6e74c4aa1e9fc8e8813d38f345178045c0da50",
      "bytes": 1537
    },
    {
      "path": "unitree_g1/README.md",
      "git_blob": "a169cb588dc9dd7eedbbba1db47188e1ccb334b7",
      "sha256": "e0ca5e85f68ff9554631c3ea6ac624b469d6018a37e273daa1234e43e3ad4395",
      "bytes": 2202
    },
    {
      "path": "unitree_g1/assets/head_link.STL",
      "git_blob": "2ee5fba15de3ccd4c31774bc7a66de7aeefab770",
      "sha256": "005fb67fbd3eff94aa8bf4a6e83238174e9f91b6721f7111594322f223724411",
      "bytes": 932784
    },
    {
      "path": "unitree_g1/assets/left_ankle_pitch_link.STL",
      "git_blob": "69de8490184afc698f633e34bb74e65351bd4689",
      "sha256": "d49e3abc6f5b12e532062cd575b87b5ef40cd2a3fc18f54a1ca5bba4f773d51d",
      "bytes": 71184
    },
    {
      "path": "unitree_g1/assets/left_ankle_roll_link.STL",
      "git_blob": "8864e9f98103190883d1ba027aba5469925f2bca",
      "sha256": "c4092af943141d4d9f74232f3cfa345afc6565f46a077793b8ae0e68b39dc33f",
      "bytes": 653384
    },
    {
      "path": "unitree_g1/assets/left_elbow_link.STL",
      "git_blob": "1a96d99ba469960173129084ab6dd3bf8a732a71",
      "sha256": "fa752198accd104d5c4c3a01382e45165b944fbbc5acce085059223324e5bed3",
      "bytes": 88784
    },
    {
      "path": "unitree_g1/assets/left_hand_index_0_link.STL",
      "git_blob": "8069369afd690192ef592cbe502082ebb889fd38",
      "sha256": "6b35f2f77211d5a366f0b9a4e47c4ee35e536731266f1a34e9efa12db579b892",
      "bytes": 475984
    },
    {
      "path": "unitree_g1/assets/left_hand_index_1_link.STL",
      "git_blob": "89d231d7e896a8ca5955a692980aa7d4a83d8905",
      "sha256": "9e315ebc8a7a0cb98e033985b586b20d81cf8aa761181ae61ce56fcb14077a06",
      "bytes": 1521784
    },
    {
      "path": "unitree_g1/assets/left_hand_middle_0_link.STL",
      "git_blob": "8069369afd690192ef592cbe502082ebb889fd38",
      "sha256": "6b35f2f77211d5a366f0b9a4e47c4ee35e536731266f1a34e9efa12db579b892",
      "bytes": 475984
    },
    {
      "path": "unitree_g1/assets/left_hand_middle_1_link.STL",
      "git_blob": "89d231d7e896a8ca5955a692980aa7d4a83d8905",
      "sha256": "9e315ebc8a7a0cb98e033985b586b20d81cf8aa761181ae61ce56fcb14077a06",
      "bytes": 1521784
    },
    {
      "path": "unitree_g1/assets/left_hand_palm_link.STL",
      "git_blob": "7d595ed8fb2f20363c4b20eeb9e5b8f564c52191",
      "sha256": "23a486b75bd78a9bf03cec25d84d87f97f3dae038cf21a743b6d469b337e4004",
      "bytes": 2140184
    },
    {
      "path": "unitree_g1/assets/left_hand_thumb_0_link.STL",
      "git_blob": "3028bb4d6e1ae3d30d2504259c08e4106bbacf63",
      "sha256": "a90c721661c0622685488a3c74d1e122c7da89242d3a1daef75edb83422d05e0",
      "bytes": 8884
    },
    {
      "path": "unitree_g1/assets/left_hand_thumb_1_link.STL",
      "git_blob": "d1c080c86e1d11fb0c8e7e58afc57863acc78280",
      "sha256": "445c54a45bc13ce36001556f66bc0f49c83cb40321205ae4d676bb2874325684",
      "bytes": 475984
    },
    {
      "path": "unitree_g1/assets/left_hand_thumb_2_link.STL",
      "git_blob": "8b32e966348f646fe4e39fe929a10c6d2c766579",
      "sha256": "3d8dbe5085acfc213d21aa8b0782e89cd79084e9678f3a85fc7b04a86b029db5",
      "bytes": 1521784
    },
    {
      "path": "unitree_g1/assets/left_hip_pitch_link.STL",
      "git_blob": "5b751c767ecf03b29c707b19f1faf5367e8d33d2",
      "sha256": "4725168105ee768ee31638ef22b53f6be2d7641bfd7cfefe803488d884776fa4",
      "bytes": 181684
    },
    {
      "path": "unitree_g1/assets/left_hip_roll_link.STL",
      "git_blob": "778437ffe61731915fa4cb7cf2390e9cbe738c43",
      "sha256": "91f25922ee8a7c3152790051bebad17b4d9cd243569c38fe340285ff93a97acf",
      "bytes": 192184
    },
    {
      "path": "unitree_g1/assets/left_hip_yaw_link.STL",
      "git_blob": "383093ab96ed3a099ab79f5d6ed144fc0b7067a9",
      "sha256": "a16d88aa6ddac8083aa7ad55ed317bea44b1fa003d314fba88965b7ed0f3b55b",
      "bytes": 296284
    },
    {
      "path": "unitree_g1/assets/left_knee_link.STL",
      "git_blob": "f2e98e54e8f1980eb62ad25c7a838044c23bbadf",
      "sha256": "8d92b9e3d3a636761150bb8025e32514c4602b91c7028d523ee42b3e632de477",
      "bytes": 854884
    },
    {
      "path": "unitree_g1/assets/left_rubber_hand.STL",
      "git_blob": "c44830f1fd519ee28750cad04d7d0adb209c265f",
      "sha256": "cff2221a690fa69303f61fce68f2d155c1517b52efb6ca9262dd56e0bc6e70fe",
      "bytes": 2287484
    },
    {
      "path": "unitree_g1/assets/left_shoulder_pitch_link.STL",
      "git_blob": "e698311fb12d3f22f018b668c40dab667c39b8d3",
      "sha256": "f0d1cfd02fcf0d42f95e678eeca33da3afbcc366ffba5c052847773ec4f31d52",
      "bytes": 176784
    },
    {
      "path": "unitree_g1/assets/left_shoulder_roll_link.STL",
      "git_blob": "80bca84aca41137f8270fb35e263dcc5d9658e43",
      "sha256": "fb9df21687773522598dc384f1a2945c7519f11cbc8bd372a49170316d6eee88",
      "bytes": 400284
    },
    {
      "path": "unitree_g1/assets/left_shoulder_yaw_link.STL",
      "git_blob": "281e699055ffafe094f52a440547eb4b64f83bfa",
      "sha256": "1aa97e9748e924336567992181f78c7cd0652fd52a4afcca3df6b2ef6f9e712e",
      "bytes": 249184
    },
    {
      "path": "unitree_g1/assets/left_wrist_pitch_link.STL",
      "git_blob": "82cc224a8e41251d879502f9809e31d0988ec7f9",
      "sha256": "b251d8e05047f695d0f536cd78c11973cfa4e78d08cfe82759336cc3471de3a9",
      "bytes": 85984
    },
    {
      "path": "unitree_g1/assets/left_wrist_roll_link.STL",
      "git_blob": "f3c263a7ab3fc1e902bf2513064d4bc666c6b59f",
      "sha256": "edc387c9a0ba8c2237e9b296d32531426fabeb6f53e58df45c76106bca74148c",
      "bytes": 356184
    },
    {
      "path": "unitree_g1/assets/left_wrist_yaw_link.STL",
      "git_blob": "31be4fd45fa18987b35b3386fdce2ce98c798774",
      "sha256": "83f8fb3a726bf9613d65dd14f0f447cb918c3c95b3938042a0c9c09749267d3b",
      "bytes": 318684
    },
    {
      "path": "unitree_g1/assets/logo_link.STL",
      "git_blob": "e9792098504b64b359fbffa983373e5e6fa1b50a",
      "sha256": "8571a0a19bc4916fa55f91449f51d5fdefd751000054865a842449429d5f155b",
      "bytes": 243384
    },
    {
      "path": "unitree_g1/assets/pelvis.STL",
      "git_blob": "691a779b9c9f4c97f48eaa9edf9eb336ca3b4411",
      "sha256": "5ba6bbc888e630550140d3c26763f10206da8c8bd30ed886b8ede41c61f57a31",
      "bytes": 1060884
    },
    {
      "path": "unitree_g1/assets/pelvis_contour_link.STL",
      "git_blob": "42434339abf5a0a3816f890389e3e61af3b1e03c",
      "sha256": "5cc5c2c7a312329e3feeb2b03d3fc09fc29705bd01864f6767e51be959662420",
      "bytes": 1805184
    },
    {
      "path": "unitree_g1/assets/right_ankle_pitch_link.STL",
      "git_blob": "e77d8a2fe1e5d56fac049833d254d6ffa4f6b350",
      "sha256": "15be426539ec1be70246d4d82a168806db64a41301af8b35c197a33348c787a9",
      "bytes": 71184
    },
    {
      "path": "unitree_g1/assets/right_ankle_roll_link.STL",
      "git_blob": "d4261dd7ccf39dd9c54cad37c1982f1d50e6fccc",
      "sha256": "4b66222ea56653e627711b56d0a8949b4920da5df091da0ceb343f54e884e3a5",
      "bytes": 653784
    },
    {
      "path": "unitree_g1/assets/right_elbow_link.STL",
      "git_blob": "f259e3812efb9985d6463c04d3e8a4b53793a699",
      "sha256": "1be925d7aa268bb8fddf5362b9173066890c7d32092c05638608126e59d1e2ab",
      "bytes": 88784
    },
    {
      "path": "unitree_g1/assets/right_hand_index_0_link.STL",
      "git_blob": "f87ad3212b5d52b40d8017e5cf7fc3caf78e51e4",
      "sha256": "12ab4300c95e437e834f9aef772b3b431c671bf34338930b52ad11aef73bbd0d",
      "bytes": 475984
    },
    {
      "path": "unitree_g1/assets/right_hand_index_1_link.STL",
      "git_blob": "6dea51ad93c8a64ec9951f4914fa16f749ea176c",
      "sha256": "c9c34efce4563cacdcfd29fc838a982976d40f5442c71219811dcbbf3923a33d",
      "bytes": 1521784
    },
    {
      "path": "unitree_g1/assets/right_hand_middle_0_link.STL",
      "git_blob": "f87ad3212b5d52b40d8017e5cf7fc3caf78e51e4",
      "sha256": "12ab4300c95e437e834f9aef772b3b431c671bf34338930b52ad11aef73bbd0d",
      "bytes": 475984
    },
    {
      "path": "unitree_g1/assets/right_hand_middle_1_link.STL",
      "git_blob": "6dea51ad93c8a64ec9951f4914fa16f749ea176c",
      "sha256": "c9c34efce4563cacdcfd29fc838a982976d40f5442c71219811dcbbf3923a33d",
      "bytes": 1521784
    },
    {
      "path": "unitree_g1/assets/right_hand_palm_link.STL",
      "git_blob": "5ae00a783df3e5744ebce98ab13f9f3591848e7a",
      "sha256": "86c0b231cc44477d64a6493e5a427ba16617a00738112dd187c652675b086fb9",
      "bytes": 2140184
    },
    {
      "path": "unitree_g1/assets/right_hand_thumb_0_link.STL",
      "git_blob": "1cae7f18e16605cb9d6b1d1a0cf6e5c5c360a344",
      "sha256": "544298d0ea1088f5b276a10cc6a6a9e533efdd91594955fdc956c46211d07f83",
      "bytes": 8884
    },
    {
      "path": "unitree_g1/assets/right_hand_thumb_1_link.STL",
      "git_blob": "c141fbf5a61744444b4a6b70d5b8fe947ff167ae",
      "sha256": "0a9a820da8dd10f298778b714f1364216e8a5976f4fd3a05689ea26327d44bf6",
      "bytes": 475984
    },
    {
      "path": "unitree_g1/assets/right_hand_thumb_2_link.STL",
      "git_blob": "e942923c50993a56cfeb29040066b1da1f9d5770",
      "sha256": "3f1bfb37668e8f61801c8d25f171fa1949e08666be86c67acad7e0079937cc45",
      "bytes": 1521784
    },
    {
      "path": "unitree_g1/assets/right_hip_pitch_link.STL",
      "git_blob": "998a0a0f5c248b217cf82c5088d6d365d9654ecd",
      "sha256": "e4f3c99d7f4a7d34eadbef9461fc66e3486cb5442db1ec50c86317d459f1a9c6",
      "bytes": 181284
    },
    {
      "path": "unitree_g1/assets/right_hip_roll_link.STL",
      "git_blob": "47b2eebdd36c7289679eebb9583c65a15514e194",
      "sha256": "4c254ef66a356f492947f360dd931965477b631e3fcc841f91ccc46d945d54f6",
      "bytes": 192684
    },
    {
      "path": "unitree_g1/assets/right_hip_yaw_link.STL",
      "git_blob": "371856427c7cc31ae7463c83f00ef6652c72d672",
      "sha256": "e479c2936ca2057e9eb2f7dff6c189b7419d7b8484dea0b298cbb36a2a6aa668",
      "bytes": 296284
    },
    {
      "path": "unitree_g1/assets/right_knee_link.STL",
      "git_blob": "76d21a3d81e4e34520c5d6b3f28d7e43c1874364",
      "sha256": "63c4008449c9bbe701a6e2b557b7a252e90cf3a5abcf54cee46862b9a69f8ec8",
      "bytes": 852284
    },
    {
      "path": "unitree_g1/assets/right_rubber_hand.STL",
      "git_blob": "0aacffbb8168f0bb588f8cba3f37f9e2c6e0421a",
      "sha256": "99533b778bca6246144fa511bb9d4e555e075c641f2a0251e04372869cd99d67",
      "bytes": 2192684
    },
    {
      "path": "unitree_g1/assets/right_shoulder_pitch_link.STL",
      "git_blob": "3f5b4ed47ade68e83f617ef3fd65cb810e9b0e07",
      "sha256": "24cdb387e0128dfe602770a81c56cdce3a0181d34d039a11d1aaf8819b7b8c02",
      "bytes": 176784
    },
    {
      "path": "unitree_g1/assets/right_shoulder_roll_link.STL",
      "git_blob": "179d61753d48b3a55165b81ded2c14e84deb81c2",
      "sha256": "962b97c48f9ce9e8399f45dd9522e0865d19aa9fd299406b2d475a8fc4a53e81",
      "bytes": 401884
    },
    {
      "path": "unitree_g1/assets/right_shoulder_yaw_link.STL",
      "git_blob": "2ba6076a8853edac5e3e17cffd2c256318e88d92",
      "sha256": "a0b76489271da0c72461a344c9ffb0f0c6e64f019ea5014c1624886c442a2fe5",
      "bytes": 249984
    },
    {
      "path": "unitree_g1/assets/right_wrist_pitch_link.STL",
      "git_blob": "da194543c40df9d492abb0553c06cc614a78caae",
      "sha256": "d22f8f3b3127f15a63e5be1ee273cd5075786c3142f1c3d9f76cbf43d2a26477",
      "bytes": 79584
    },
    {
      "path": "unitree_g1/assets/right_wrist_roll_link.STL",
      "git_blob": "26868d2282b7e38c2ba40e00968d2c92c421fbd2",
      "sha256": "a7ee9212ff5b94d6cb7f52bb1bbf3f352194d5b598acff74f4c77d340c5b344f",
      "bytes": 356084
    },
    {
      "path": "unitree_g1/assets/right_wrist_yaw_link.STL",
      "git_blob": "d788902867014c5984e6029fce822508579f73dc",
      "sha256": "bc9dece2d12509707e0057ba2e48df8f3d56db0c79410212963a25e8a50f61a6",
      "bytes": 341484
    },
    {
      "path": "unitree_g1/assets/torso_link_rev_1_0.STL",
      "git_blob": "8a759a709750ad97e1f372db0ebbff246daedcc1",
      "sha256": "11ddb46f2098efbbd8816b1d65893632d8e78be936376c7cdcd6771899ccc723",
      "bytes": 2570584
    },
    {
      "path": "unitree_g1/assets/waist_roll_link_rev_1_0.STL",
      "git_blob": "a64f330c592582dc31cdf38f4d08cfff06681c5f",
      "sha256": "b67c347a05abc3e8ddae600d98a082bee273bb39f8e651647708b0a7140a8a97",
      "bytes": 85884
    },
    {
      "path": "unitree_g1/assets/waist_yaw_link_rev_1_0.STL",
      "git_blob": "0fabb63d37627cb77f64c5d2a46cf25d4acc66fc",
      "sha256": "ec6db442b11f25eed898b5add07940c85d804f300de24dcbd264ccd8be7d554c",
      "bytes": 619984
    },
    {
      "path": "unitree_g1/g1.png",
      "git_blob": "8c4dde8b44175ab0e62e35c9cd82a5879a4f9330",
      "sha256": "72bb2dd0bf7fab732229554d1bd80b561aa161a9dabe45778ffa70193e05e1e7",
      "bytes": 1781215
    },
    {
      "path": "unitree_g1/g1.xml",
      "git_blob": "904684c4ffbed8008e9d00bec2831de9bc8a01b4",
      "sha256": "106adfe8ad759da081d4eaef3a34fc28d6c4c99f3c7f4a385decbac402a51489",
      "bytes": 23057
    },
    {
      "path": "unitree_g1/g1_mjlab.xml",
      "git_blob": "cdc0a56c976e5ec9d2c46a47c796e092dea0f9c2",
      "sha256": "aa5cf933abefb329235da4c2e3d3334c00535660b89075a8dfef4addf34a0b19",
      "bytes": 22396
    },
    {
      "path": "unitree_g1/g1_mjx.xml",
      "git_blob": "167e66a1f0220e5ad2be89a42be701e9253c613c",
      "sha256": "34de7721f57df7e93e5f43251451018ba661fbfe34a62fb7bd79c69162fffebe",
      "bytes": 27597
    },
    {
      "path": "unitree_g1/g1_mjx_colliders.png",
      "git_blob": "90040b840e53cd4881b84ff6e92b19a711330227",
      "sha256": "3dd0142a0fcd8f0a1f961c2f95e46b8f07b56a30b89fc78b8969d6c3aea2cc7e",
      "bytes": 14340
    },
    {
      "path": "unitree_g1/g1_with_hands.png",
      "git_blob": "27bdf3ba72607924d414df9210f4e50d08c14794",
      "sha256": "4fd1714729f70cacd6859960b80affff75cc6e50c0f7e92eeabb8f8d2fee14e8",
      "bytes": 1786643
    },
    {
      "path": "unitree_g1/g1_with_hands.xml",
      "git_blob": "fddc797985ccca1ab50d40ca70d7a2222c930595",
      "sha256": "a6d88c9efde50e9715c71e590ce1a8d3515a0099df7f36e62add8204dae758ad",
      "bytes": 34372
    },
    {
      "path": "unitree_g1/scene.xml",
      "git_blob": "dc0f7de0f4401a9d1d028b3ec9d7068edbe59a10",
      "sha256": "eee015f65b1049bb1ff55eb971cda22c260b9da7fd57c0bd7f63d85141c9db17",
      "bytes": 833
    },
    {
      "path": "unitree_g1/scene_mjx.xml",
      "git_blob": "f598e1cf9cb910f092e951b47817e1f9c58212d3",
      "sha256": "3dc43a7ef6f232b60e4fb65a456c3b6aeb54afb141f2a45170cb522f81d0636c",
      "bytes": 7466
    },
    {
      "path": "unitree_g1/scene_with_hands.xml",
      "git_blob": "67468b7fcb4fdc2645b9acd9ae513572ed46a4ea",
      "sha256": "8c42984b0c53a71792758be8f4623c14283bb01473b48f2f5176b990617eee4c",
      "bytes": 854
    }
  ]
}
```

</details>

## packaging/patches/axinfra-stream-context.patch

SHA256：`05ba85f7fcd447642caf33031bacd9072be2204a517ec9df73084c25b6a3d8a5`

<details>
<summary>展开完整源码</summary>

```diff
--- a/axinfra/_src/context.py
+++ b/axinfra/_src/context.py
@@ -263,10 +263,13 @@
         if not self.musa_stream:
             return
 
-        if self.owner:
-            runtime.core.ax_musa_stream_destroy(self.device.context, self.musa_stream)
-        else:
-            runtime.core.ax_musa_stream_unregister(self.device.context, self.musa_stream)
+        # GPUFree 2026-11-28: external stream cleanup needs its owning context.
+        # Match the context guard already used by Graph.__del__ in this module.
+        with self.device.context_guard:
+            if self.owner:
+                runtime.core.ax_musa_stream_destroy(self.device.context, self.musa_stream)
+            else:
+                runtime.core.ax_musa_stream_unregister(self.device.context, self.musa_stream)
 
     @property
     def cached_event(self) -> Event:
```

</details>

## packaging/patches/optional-host-solver-exit.patch

SHA256：`799c971ada5ae628dee33158afe050946fe30444335baf8ea6082f25d13621a5`

<details>
<summary>展开完整源码</summary>

```diff
--- a/mujoco_warp/_src/mujoco_musa/solver.py
+++ b/mujoco_warp/_src/mujoco_musa/solver.py
@@ -14,6 +14,8 @@
 # ==============================================================================
 
 from math import ceil
+import os
+GPUFREE_HOST_EARLY_EXIT_DEFAULT = os.getenv('GPUFREE_MUSA_HOST_EARLY_EXIT', '0') == '1'
 
 import axinfra as ax
 
@@ -547,12 +549,20 @@
     # )
     for _ in range(m.opt.iterations):
       _solver_iteration(m, d, step_size_cost)
+      # GPUFree 2026-11-28: optional host scheduling after all worlds converge.
+      # Native math/tolerances are unchanged. Disable this during graph capture.
+      if getattr(m.opt, "gpufree_host_early_exit", GPUFREE_HOST_EARLY_EXIT_DEFAULT) and d.efc.done.numpy().all():
+        break
   else:
     # This branch is mostly for when JAX is used as it is currently not compatible
     # with CUDA graph conditional.
     # It should be removed when JAX becomes compatible.
     for _ in range(m.opt.iterations):
       _solver_iteration(m, d, step_size_cost)
+      # GPUFree 2026-11-28: optional host scheduling after all worlds converge.
+      # Native math/tolerances are unchanged. Disable this during graph capture.
+      if getattr(m.opt, "gpufree_host_early_exit", GPUFREE_HOST_EARLY_EXIT_DEFAULT) and d.efc.done.numpy().all():
+        break
 
 
 def solve(m: mjmtp.Model, d: mjmtp.Data):
```

</details>

## packaging/patches/scratch-cache-dtype.patch

SHA256：`34ffc84ab43b6ae47396bade1837070cd036b983324c47e3c4d06f46154edefa`

<details>
<summary>展开完整源码</summary>

```diff
--- a/mujoco_warp/_src/mujoco_musa/cached_array.py
+++ b/mujoco_warp/_src/mujoco_musa/cached_array.py
@@ -21,6 +21,11 @@
 def get_cached_array(key: str, shape = None, dtype = None) -> ax.array:
   if shape == None or dtype == None:
     return array_cache[key] if key in array_cache else None
+  # GPUFree 2026-11-28: ax.array canonicalizes builtin scalar dtypes.
+  # Compare canonical types so warmup actually retains scratch allocations.
+  from axinfra._src.types import type_to_warp
+  dtype = type_to_warp(dtype)
+  shape = (shape,) if isinstance(shape, int) else tuple(shape)
   if key not in array_cache or array_cache[key].shape != shape or array_cache[key].dtype != dtype:
     array_cache[key] = ax.empty(shape=shape, dtype=dtype)
   return array_cache[key]
```

</details>

## packaging/playground-g1.lock.json

SHA256：`16a8874143f3e50a9254edf102e386537bad3b1b81cda9c25476bd135157883a`

<details>
<summary>展开完整源码</summary>

```json
{
  "repository": "https://github.com/google-deepmind/mujoco_playground",
  "commit": "e8fd2fb4b0372960b0fa785e08c31f1e0960b44e",
  "files": [
    {
      "path": "rss2025/mujoco_playground/_src/locomotion/g1/base.py",
      "url": "https://raw.githubusercontent.com/google-deepmind/mujoco_playground/e8fd2fb4b0372960b0fa785e08c31f1e0960b44e/rss2025/mujoco_playground/_src/locomotion/g1/base.py",
      "sha256": "caf4b01cc370593b326dd470a34887a386b37612c6b38f2e4aa5b609e3a25d6c",
      "bytes": 3953
    },
    {
      "path": "rss2025/mujoco_playground/_src/locomotion/g1/g1_constants.py",
      "url": "https://raw.githubusercontent.com/google-deepmind/mujoco_playground/e8fd2fb4b0372960b0fa785e08c31f1e0960b44e/rss2025/mujoco_playground/_src/locomotion/g1/g1_constants.py",
      "sha256": "ba39f2e8a96c33c63d4177c4422a0410f9368e622bda847c5a0a93b57b604fb7",
      "bytes": 2257
    },
    {
      "path": "rss2025/mujoco_playground/_src/locomotion/g1/xmls/g1_mjx_feetonly.xml",
      "url": "https://raw.githubusercontent.com/google-deepmind/mujoco_playground/e8fd2fb4b0372960b0fa785e08c31f1e0960b44e/rss2025/mujoco_playground/_src/locomotion/g1/xmls/g1_mjx_feetonly.xml",
      "sha256": "fae73d06ae6957ab38e59c67cac5b3665db6de27cd741602dd93951e3f82b72c",
      "bytes": 33663
    },
    {
      "path": "rss2025/mujoco_playground/_src/locomotion/g1/xmls/scene_mjx_feetonly_flat_terrain.xml",
      "url": "https://raw.githubusercontent.com/google-deepmind/mujoco_playground/e8fd2fb4b0372960b0fa785e08c31f1e0960b44e/rss2025/mujoco_playground/_src/locomotion/g1/xmls/scene_mjx_feetonly_flat_terrain.xml",
      "sha256": "a05233736c914984859fc0c94161036363a8972760699a59471fdd2aecb0bf2e",
      "bytes": 1672
    },
    {
      "path": "rss2025/mujoco_playground/_src/locomotion/g1/xmls/scene_mjx_feetonly.xml",
      "url": "https://raw.githubusercontent.com/google-deepmind/mujoco_playground/e8fd2fb4b0372960b0fa785e08c31f1e0960b44e/rss2025/mujoco_playground/_src/locomotion/g1/xmls/scene_mjx_feetonly.xml",
      "sha256": "788a0dd038ac3842dd01dba9d92e824bfbdcb39e909a467de11393e661c177d5",
      "bytes": 974
    },
    {
      "path": "rss2025/mujoco_playground/_src/locomotion/g1/xmls/sensor.xml",
      "url": "https://raw.githubusercontent.com/google-deepmind/mujoco_playground/e8fd2fb4b0372960b0fa785e08c31f1e0960b44e/rss2025/mujoco_playground/_src/locomotion/g1/xmls/sensor.xml",
      "sha256": "9f290a8614700c4fe51323208bf91594d960bcf5622806aeda6f9722d754e56a",
      "bytes": 915
    },
    {
      "path": "rss2025/mujoco_playground/experimental/sim2sim/onnx/g1_policy.onnx",
      "url": "https://raw.githubusercontent.com/google-deepmind/mujoco_playground/e8fd2fb4b0372960b0fa785e08c31f1e0960b44e/rss2025/mujoco_playground/experimental/sim2sim/onnx/g1_policy.onnx",
      "sha256": "db2eb258494c1297c43d2b9ffa94cdbde97654c2a44cbab0b40fd4b990752a5b",
      "bytes": 903543
    },
    {
      "path": "LICENSE",
      "url": "https://raw.githubusercontent.com/google-deepmind/mujoco_playground/e8fd2fb4b0372960b0fa785e08c31f1e0960b44e/LICENSE",
      "sha256": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
      "bytes": 11358
    }
  ]
}
```

</details>

## packaging/requirements-g1.txt

SHA256：`f2112bc2e02b4bfe32962a842cd534bd533d00cc86fde08915164cb967414654`

<details>
<summary>展开完整源码</summary>

```text
onnx==1.17.0
onnxruntime==1.23.2
```

</details>

## packaging/source-lock.json

SHA256：`6298121a8c9178da82d1347eb1dd186a8a6a1efddf85af7415f8d071b72f1e86`

<details>
<summary>展开完整源码</summary>

```json
{
  "checked_at": "2026-11-28",
  "repositories": [
    {
      "name": "mujoco_warp_musa_c",
      "url": "https://github.com/MooreThreads/mujoco_warp_musa_c",
      "commit": "ff587abf71f3f93adfd293003a9d42268ca2a40c",
      "path": "sources/mujoco_warp_musa_c",
      "archive_sha256": "8e177509c85f3b5132b4e4ff34557c4b7a3a2b2410a9186e920c5ec10136facb"
    },
    {
      "name": "mujoco_musa",
      "url": "https://github.com/MooreThreads/mujoco_musa",
      "commit": "dcf16eb7bd0783af070e09168ed2b0f6c5deb009",
      "path": "sources/mujoco_warp_musa_c/dependencies/mujoco-musa",
      "archive_sha256": "0b225f77c189656f5f978cb13691839f4d8aeef5759fdf9f9b9d3100c2462988"
    },
    {
      "name": "axInfrastructure",
      "url": "https://github.com/MooreThreads/axInfrastructure",
      "commit": "9f838fe4e894335068f5883ed00f2fac4bfff046",
      "path": "sources/mujoco_warp_musa_c/dependencies/mujoco-musa/dependencies/axinfra",
      "archive_sha256": "11ae3a864df68aac58ef5809d8d9f53b823664cb69bba18a62a2edb5e0561093"
    }
  ]
}
```

</details>

## requirements.txt

SHA256：`d0775fa57013ccf6c94fd423a7e769120ee93ed5c815b684611737f4ae8447f7`

<details>
<summary>展开完整源码</summary>

```text
# Vendor torch and torch_musa are inherited; no PyPI torch replacement.
numpy==1.26.4
mujoco==3.4.0
cmake==3.31.6
gymnasium==1.2.1
stable-baselines3==2.7.0
imageio==2.38.0
imageio-ffmpeg==0.6.0
PyOpenGL==3.1.10
opencv-python-headless==4.11.0.86
# Runtime/report/notebook/test tools observed on this GPUFree base image.
absl-py==2.5.0
etils[epath]==1.13.0
psutil==7.2.2
scipy==1.15.3
PyYAML==6.0.3
matplotlib==3.10.9
Pillow==12.3.0
mistune==3.4.0
tensorboard==2.20.0
nbconvert==7.17.2
nbformat==5.11.1
ipykernel==7.3.0
```

</details>

## scripts/aggregate_benchmark.py

SHA256：`b4a9558eba74bce5443a5ebba8a98f9a16176621601b3cce854310f4120ec318`

<details>
<summary>展开完整源码</summary>

```python
"""Preserve completed trials and explicitly mark the incomplete graph stress."""
import json
from pathlib import Path
import mujoco
from native_smoke import load_model

root=Path(__file__).resolve().parents[1]
rows=json.loads((root/'artifacts/g1-throughput/progress.json').read_text())
assert len(rows)==12 and all(len(r['seconds'])==5 and r['all_worlds_finite'] for r in rows)
for row in rows:row['provenance']='artifacts/g1-throughput/progress.json'
model,_,path=load_model('g1')
report={'model':str(path),'mujoco':mujoco.__version__,'steps_per_trial':256,'warmup_steps':16,'trials':5,
        'timestep':model.opt.timestep,'solver_iterations':model.opt.iterations,'ls_iterations':model.opt.ls_iterations,
        'integrator':int(model.opt.integrator),'rows':rows,'graph_stress_accepted':False,
        'incomplete_graph_worlds':[32,128,512,2048],
        'failure_logs':[f'artifacts/g1-throughput{suffix}.log' for suffix in ('','-r2','-r3','-r4','-r5')],
        'scope':'Passive fixed home control; robot can fall. Physics only; excludes policy, reward, reset and rendering. Each listed row completed five trials. Incomplete graph configurations are not assigned throughput.',
        'concurrency':'Measurements ran without other training jobs; later diagnostics used separate processes.'}
out=root/'artifacts/g1-throughput-recorded';out.mkdir(exist_ok=True)
(out/'result.json').write_text(json.dumps(report,indent=2))
print(json.dumps({'completed_rows':len(rows),'graph_stress_accepted':False,'incomplete_graph_worlds':report['incomplete_graph_worlds']}))
```

</details>

## scripts/apply_patches.py

SHA256：`dbc1a59cffa2d8b6adfbc0b10475c89629fb8aba6723287a3ba186d09f2c559d`

<details>
<summary>展开完整源码</summary>

```python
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
```

</details>

## scripts/build_vendor.sh

SHA256：`76821fd5211b6af4ff90c1201e80d02c114ce1f8b025eacbb4c155d7b80e0bb1`

<details>
<summary>展开完整源码</summary>

```bash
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
```

</details>

## scripts/check_musa_optimizer.py

SHA256：`18820cb7841e4dbbae4d94b6c3c9951d07d1a262f10cf730f1daf2f2d3e21089`

<details>
<summary>展开完整源码</summary>

```python
"""Measure optimizer compatibility on the actual MUSA device, not robot learning."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import time
import torch
import torch_musa

ROOT=Path(__file__).resolve().parents[1]

class Networks(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.pi=torch.nn.Sequential(torch.nn.Linear(50,128),torch.nn.Tanh(),torch.nn.Linear(128,128),torch.nn.Tanh(),torch.nn.Linear(128,12))
        self.vf=torch.nn.Sequential(torch.nn.Linear(50,128),torch.nn.Tanh(),torch.nn.Linear(128,128),torch.nn.Tanh(),torch.nn.Linear(128,1))
        self.log_std=torch.nn.Parameter(torch.full((12,),-1.))
    def loss(self,x):return self.pi(x).square().mean()+self.vf(x).square().mean()+.01*self.log_std.square().mean()

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--updates',type=int,default=100);a=p.parse_args()
    out=ROOT/a.out;out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,out/'code.py')
    torch.set_num_threads(1);torch.manual_seed(7);original=Networks();x=torch.randn(512,50)
    cpu=copy.deepcopy(original);optimizer=torch.optim.Adam(cpu.parameters(),lr=3e-4,eps=1e-5,foreach=False)
    cpu.loss(x).backward();optimizer.step()
    rows=[]
    for mode in ['plain','foreach','fused']:
        try:
            model=copy.deepcopy(original).to('musa');data=x.to('musa')
            kwargs={'foreach':False} if mode=='plain' else {mode:True}
            opt=torch.optim.Adam(model.parameters(),lr=3e-4,eps=1e-5,**kwargs)
            model.loss(data).backward();opt.step();torch.musa.synchronize()
            error=max(float((p.detach().cpu()-q.detach()).abs().max()) for p,q in zip(model.parameters(),cpu.parameters()))
            assert error<1e-5,error
            for _ in range(10):opt.zero_grad();model.loss(data).backward();opt.step()
            torch.musa.synchronize();start=time.perf_counter()
            for _ in range(a.updates):opt.zero_grad();model.loss(data).backward();opt.step()
            torch.musa.synchronize();elapsed=time.perf_counter()-start
            rows.append({'mode':mode,'passed':True,'first_update_cpu_max_error':error,'updates':a.updates,'wall_seconds':elapsed,
                         'parameter_devices':sorted({str(p.device) for p in model.parameters()}),'gradient_devices':sorted({str(p.grad.device) for p in model.parameters()})})
        except Exception as error:
            rows.append({'mode':mode,'passed':False,'error':str(error)})
        print(json.dumps(rows[-1]),flush=True)
    (out/'result.json').write_text(json.dumps({'scope':'Synthetic actor/critic optimizer check; not G1 throughput or walking',
                                               'torch':torch.__version__,'torch_musa':torch_musa.__version__,'rows':rows},indent=2))

if __name__=='__main__':main()
```

</details>

## scripts/dashboard.py

SHA256：`be1831078fab75a9250b724d75e074176d88ac78fdf834ef68e704585df56b69`

<details>
<summary>展开完整源码</summary>

```python
"""Serve a self-contained GPUFree lab through the existing Jupyter files route."""
import argparse
import base64
import html
import json
import os
from urllib.parse import quote
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]

def read(path,default=None):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return default

def video(path):
    if not path.exists():return '<div class="pending">评估视频将在本轮训练完成后出现</div>'
    src='data:video/mp4;base64,'+base64.b64encode(path.read_bytes()).decode()
    return f'<video controls muted loop playsinline preload="metadata" src="{src}"></video>'

def chart(rows):
    pts=[(r['steps'],r['mean_episode_length']) for r in rows if r.get('mean_episode_length') is not None]
    if not pts:return '<div class="pending">正在采样，等待第一批训练指标</div>'
    xmax=max(x for x,y in pts);ymax=max(1000,max(y for x,y in pts))
    points=' '.join(f'{55+x/xmax*760:.2f},{215-y/ymax*180:.2f}' for x,y in pts)
    return f'<svg viewBox="0 0 850 250" aria-label="真实训练的回合长度曲线"><path d="M55 30V215H820" fill="none" stroke="#456075"/><text x="4" y="38">{ymax:.0f}</text><text x="25" y="220">0</text><text x="55" y="243">0</text><text x="660" y="243">{xmax:,} 次采样</text><polyline points="{points}" fill="none" stroke="#66edbb" stroke-width="3"/></svg>'

def panel(task,title,description,selection=None):
    paths=sorted(ROOT.glob(f'artifacts/{task}-native-*/progress.json'),key=lambda p:p.stat().st_mtime)
    if not paths:return f'<section><h2>{title}</h2><p>等待实验启动</p></section>'
    chosen=(selection or {}).get(task)
    run=ROOT/chosen if chosen else paths[-1].parent
    result=read(run/'result.json',{})
    progress=read(run/'progress.json',{})
    baseline=read(run/'baseline.json',{})
    rows=[]
    for line in (run/'metrics.jsonl').read_text().splitlines():
        try:rows.append(json.loads(line))
        except ValueError:pass
    def mean(values):return f'{sum(values)/len(values):.1f}' if values else '待评估'
    initial=mean(result.get('baseline_lengths',baseline.get('lengths',[])))
    trained=mean(result.get('trained_lengths',[]))
    status='已完成本轮训练' if result else '正在训练 · 15 秒更新'
    note='G1 训练路径已通；稳定行走尚未达标。' if task=='g1' else '固定种子评估，单回合上限 1,000 步。'
    return f'''<section><div class="section-head"><h2>{title}</h2><span class="badge">{status}</span></div><p>{description}</p><div class="stats"><div><label>真实训练采样</label><strong>{result.get('timesteps',progress.get('steps',0)):,}</strong></div><div><label>训练前平均回合长度</label><strong>{initial}</strong></div><div><label>训练后平均回合长度</label><strong>{trained}</strong></div></div>{chart(rows)}<p class="small">曲线为训练中最近回合的平均长度；评估卡片来自相同评估种子的 10 个回合。</p><div class="videos"><div><h3>训练前 · 随机权重</h3>{video(run/'before.mp4')}</div><div><h3>训练后 · 本次策略</h3>{video(run/'after.mp4')}</div></div><p class="notice">{note}</p><p class="small">记录：{html.escape(run.name)} · <a href="../{run.relative_to(ROOT)}/result.json" target="_blank">核对原始评估</a></p></section>'''

def build(selection=None):
    g1=panel('g1','宇树 G1 · 在国产 GPU 上开始学习','29 关节 G1 模型；原生 MUSA 接触物理、状态、控制与 PPO 策略均在 S4000 上运行。',selection)
    pendulum=panel('pendulum','先学会平衡 · 最小任务跑通完整训练','倒立摆从随机权重开始。视频从本次 GPU 物理轨迹渲染，训练权重和曲线均留存。',selection)
    page='''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="15"><title>GPUFree · 国产 GPU 机器人实验室</title><style>
*{box-sizing:border-box}body{margin:0;background:#08121b;color:#e7f5f5;font:16px/1.65 system-ui,-apple-system,sans-serif}main{max-width:1230px;margin:auto;padding:30px 28px 50px}nav{display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid #203742;padding-bottom:20px}.brand{font-size:29px;letter-spacing:-.04em;font-weight:850;color:#68edbb}.brand span{font-size:14px;letter-spacing:.1em;margin-left:16px;color:#adc9ce}.status{font-size:13px;color:#9ebcc4}.hero{padding:38px 0 20px}.eyebrow{font-size:12px;letter-spacing:.2em;color:#68edbb}h1{font-size:44px;line-height:1.24;letter-spacing:-.025em;margin:15px 0 18px;max-width:930px}h1 em{color:#68edbb;font-style:normal}p{color:#a9c2cc;margin:10px 0 18px}.hero p{font-size:18px;max-width:900px}.hardware,.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:22px 0}.hardware>div{border:1px solid #23404c;border-radius:12px;background:#11232d;padding:19px 22px}.hardware strong{font-size:26px;color:#e5f7f4}.hardware label,.stats label{display:block;font-size:13px;color:#9ab9c5}.hardware small{display:block;color:#91acb8}.hardware .green{color:#68edbb}section{background:#10212d;border:1px solid #223f4b;border-radius:16px;padding:24px;margin:24px 0}.section-head{display:flex;justify-content:space-between;align-items:center;gap:16px}h2{font-size:24px;line-height:1.3;margin:0}.badge{font-size:12px;color:#86e9cb;background:#183e3e;border-radius:20px;padding:6px 13px;white-space:nowrap}.stats{border-top:1px solid #24404b;border-bottom:1px solid #24404b;padding:18px 0}.stats strong{display:block;font-size:30px;font-weight:750;color:#68edbb}.videos{display:grid;grid-template-columns:1fr 1fr;gap:20px}h3{font-size:14px;color:#b7d0d6}video{display:block;width:100%;border-radius:9px;background:#030b10;max-height:360px}.pending{padding:38px 20px;background:#0b1a23;color:#7f9fae;border-radius:8px;text-align:center}.notice{border-left:3px solid #edc578;padding:7px 14px;background:#262d2a;color:#e1d4b1;font-size:14px}.small{font-size:12px;color:#93acba}a{color:#87d7ec}svg{width:100%;max-height:290px}svg text{fill:#94b3be;font-size:12px}.action{display:inline-block;background:#68edbb;color:#08271f;text-decoration:none;padding:10px 20px;border-radius:7px;font-weight:750;margin-right:10px}footer{font-size:12px;color:#718f9c;margin-top:26px}@media(max-width:760px){main{padding:20px 14px}.hardware,.stats,.videos{grid-template-columns:1fr}h1{font-size:31px}.section-head{align-items:start;flex-direction:column}.brand span{display:none}section{padding:18px}}
</style></head><body><main><nav><div class="brand">GPUFree<span>算力自由 · ROBOTICS LAB</span></div><div class="status">MTT S4000 · 实机实验</div></nav><div class="hero"><div class="eyebrow">CREATE A POD. OPEN YOUR BROWSER. START LEARNING.</div><h1>在 <em>GPUFree</em> 浏览器里，<br>用国产 GPU 训练机器人。</h1><p>从随机权重到真实训练曲线。宇树 G1 原生 MUSA 接触仿真已跑通，最小平衡任务验证完整学习流程。</p><a class="action" target="_blank" href="__NOTEBOOK_URL__">打开训练笔记本</a><a target="_blank" href="../docs/article.html">阅读实机复现文章 →</a></div><div class="hardware"><div><label>物理仿真</label><strong class="green">S4000 / MUSA</strong><small>MuJoCo 3.4.0 原生接触物理</small></div><div><label>策略与反向传播</label><strong class="green">S4000 / MUSA</strong><small>PPO · torch_musa · 从零训练</small></div><div><label>浏览器画面</label><strong>CPU / Mesa</strong><small>复用 GPUFree 现有 Jupyter 入口</small></div></div>'''+g1+pendulum+'''<section><h2>每一次实验都有据可查</h2><p>源码锁定提交，保留构建日志、真实训练权重、物理状态轨迹、评估结果和失败记录。当前上游 779 项测试中 776 项通过、2 项盒体边碰撞失败、1 项跳过；G1 稳定行走仍需继续验证。</p><p><a href="../README.md" target="_blank">复现说明</a> · <a href="../docs/failures.md" target="_blank">失败与修复记录</a> · <a href="../packaging/source-lock.json" target="_blank">官方源码版本</a></p><p class="small">此页面展示真实实验记录。CPU 承担 Python 调度、NumPy 接口传输及画面渲染；GPU 承担原生物理、策略网络与反向传播。</p></section><footer>GPUFree / 算力自由 · 实验日期 2026-11-28 · 当前镜像封装与新 Pod 开箱验证尚未完成。</footer></main></body></html>'''
    notebook_url=os.getenv('GPUFREE_NOTEBOOK_URL')
    if not notebook_url:
        public=os.getenv('GPUFREE_BROWSER_PATH')
        if not public and ROOT.is_relative_to(Path('/root')):
            public=str(ROOT.relative_to('/root'))
        notebook_url='/lab/tree/'+quote(public+'/Browser_Lab.ipynb',safe='/') if public else '../Browser_Lab.ipynb'
    page=page.replace('__NOTEBOOK_URL__',html.escape(notebook_url,quote=True))
    dest=ROOT/'web/index.html';dest.parent.mkdir(exist_ok=True)
    temporary=dest.with_suffix('.tmp');temporary.write_text(page);temporary.replace(dest)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--watch',type=int,default=0,help='Watch this many seconds; 0 builds once')
    p.add_argument('--reference',action='store_true',help='Show the completed reference runs')
    args=p.parse_args();end=time.monotonic()+args.watch
    selection=read(ROOT/'web/reference-runs.json',{}) if args.reference else None
    while True:
        build(selection)
        if time.monotonic()>=end:break
        time.sleep(15)
```

</details>

## scripts/diagnose_box_contacts.py

SHA256：`e46566f4f587e039b6f911a0348bdad307c27b0828ac2d24895c67429a3426ae`

<details>
<summary>展开完整源码</summary>

```python
#!/usr/bin/env python3
"""Record CPU geometry and the sign conversion difference in the MUSA port."""
import ast
import json
from pathlib import Path
import mujoco
import numpy as np

root=Path(__file__).resolve().parents[1]
source=root/"sources/mujoco_warp_musa_c/mujoco_warp/_src/mujoco_musa/tests/collision_driver_test.py"
tree=ast.parse(source.read_text())
cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=="CollisionTest")
assignment=next(x for x in cls.body if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="_FIXTURES" for t in x.targets))
fixtures=ast.literal_eval(assignment.value)
results=[]
for name in ("box_box_ee","box_box_ee_deep"):
    m=mujoco.MjModel.from_xml_string(fixtures[name]);d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    p1,p2=d.geom_xpos
    r1,r2=d.geom_xmat.reshape(2,3,3)
    s1,s2=m.geom_size
    pos21=r1.T@(p2-p1);pos12=r2.T@(p1-p2)
    r21=r1.T@r2;r12=r21.T
    a21=np.abs(r21);a12=a21.T
    separation=min(np.min(-np.abs(pos21)+s1+a21@s2),np.min(-np.abs(pos12)+s2+a12@s1))
    selected=None
    for i in range(3):
        for j in range(3):
            cross=np.cross(np.eye(3)[i],r21[:,j]);length=np.linalg.norm(cross)
            if length<1e-15:continue
            cross/=length;dist=float(pos21@cross)
            c3=sum(s1[k]*abs(cross[k]) for k in range(3) if k!=i)+sum(s2[k]*a21[i,3-k-j]/length for k in range(3) if k!=j)-abs(dist)
            if c3<separation*(1-1e-12):
                separation=c3
                old=sum(1<<k for k in range(3) if k!=i and (int(cross[k]>0)^(int(dist)<0)))
                corrected=sum(1<<k for k in range(3) if k!=i and (int(cross[k]>0)^int(dist<0)))
                selected={"edge1":i,"edge2":j,"projected_distance":dist,"original_corner_bits":old,"reference_corner_bits":corrected}
    results.append({"fixture":name,"cpu_contacts":int(d.ncon),"cpu_distances":d.contact.dist.tolist(),"minimum_axis":selected})
(root/"artifacts/box-edge-diagnosis.json").write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
```

</details>

## scripts/diagnose_box_host.py

SHA256：`51eae529044f74cdef36b754476f270c2e31152f75c38c54761dcb497c9c9b68`

<details>
<summary>展开完整源码</summary>

```python
"""Run the exact shared C++ box routine on CPU to separate port/compiler effects."""
from pathlib import Path
import subprocess
import mujoco
from mujoco_warp._src.mujoco_musa.tests.collision_driver_test import CollisionTest

root=Path(__file__).resolve().parents[1]
cpp=root/"sources/mujoco_warp_musa_c/dependencies/mujoco-musa"
out=root/"artifacts/box-host";out.mkdir(exist_ok=True)
code=['#include <iostream>','#include "kernel/collision_primitive_core.ShareCode.h"',
      'int main() { using namespace MJM; using namespace MJM::ShareCode;']
for name in ("box_box_ee","box_box_ee_deep"):
    m=mujoco.MjModel.from_xml_string(CollisionTest._FIXTURES[name]);d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    def value(kind, values): return kind+'('+','.join(f'{float(x):.16g}f' if '.' in f'{float(x):.16g}' or 'e' in f'{float(x):.16g}' else f'{float(x):.16g}.0f' for x in values.flatten())+')'
    arguments=[]
    for index in range(2): arguments += [value('vec3',d.geom_xpos[index]),value('mat33',d.geom_xmat[index]),value('vec3',m.geom_size[index])]
    code.append('{ auto [dist,pos,normal] = box_box('+','.join(arguments)+');')
    code.append('std::cout << "'+name+': "; for(int i=0;i<8;i++) std::cout << dist[i] << " "; std::cout << std::endl; }')
code.append('}')
(out/"check.cpp").write_text('\n'.join(code))
command=['g++','-O0','-std=c++17','-DDEVICE_MUSA','-I/usr/local/musa/include','-I'+str(cpp/'src'),'-I'+str(cpp/'dependencies/axinfra/axinfra/native/src'),str(out/'check.cpp'),'-o',str(out/'check')]
subprocess.run(command,check=True)
subprocess.run([str(out/'check')],check=True)
runtime_code = list(code)
runtime_code[2] = '__global__ void check_kernel(const float* input) { using namespace MJM; using namespace MJM::ShareCode;'
import re
flat_values=[]
for index,line in enumerate(runtime_code):
    def runtime_arguments(match):
        kind=match.group(1); values=match.group(2).split(',')
        offset=len(flat_values); flat_values.extend(values)
        return kind+'('+','.join('input['+str(offset+j)+']' for j in range(len(values)))+')'
    if line.startswith('{ auto'):
        runtime_code[index]=re.sub(r'(vec3|mat33)\(([^()]*)\)',runtime_arguments,line)
device_code = '\n'.join(runtime_code)
device_code = device_code.replace('#include <iostream>', '#include <iostream>\n#include <cstdio>\n#include <musa_runtime.h>')
# Device printf avoids depending on C++ iostreams inside the kernel.
for name in ("box_box_ee","box_box_ee_deep"):
    device_code = device_code.replace('std::cout << "'+name+': "; for(int i=0;i<8;i++) std::cout << dist[i] << " "; std::cout << std::endl;', 'printf("'+name+': "); for(int i=0;i<8;i++) printf("%g ",double(dist[i])); printf("\\n");')
device_code += '\nint main() { float values[] = {'+','.join(flat_values)+'}; float* input; musaMalloc(&input,sizeof(values)); musaMemcpy(input,values,sizeof(values),musaMemcpyHostToDevice); check_kernel<<<1,1>>>(input); auto e=musaDeviceSynchronize(); printf("musa_status=%d\\n",int(e)); musaFree(input); return int(e); }\n'
(out/'check.mu').write_text(device_code)
for optimization in ('-O0','-O3'):
    command[0]='mcc'; command[1]=optimization; command[-3]=str(out/'check.mu'); command[-1]=str(out/('check-musa'+optimization))
    subprocess.run(command[:2]+['--offload-arch=mp_22']+command[2:],check=True)
    print('MUSA standalone',optimization,flush=True)
    subprocess.run([command[-1]],check=True)
```

</details>

## scripts/diagnose_collision_stages.py

SHA256：`e23266278d8f9fb40a01c2b22d40036f801d327c4b7b26feec55a7bfe6795932`

<details>
<summary>展开完整源码</summary>

```python
"""Localize upstream failures without changing collision kernels or tolerances."""
import json
from pathlib import Path
import axinfra as ax
import mujoco
import mujoco_warp.musa_api as mjw
from mujoco_warp._src.mujoco_musa import collision_driver as cd
from mujoco_warp._src.mujoco_musa.tests import musa_test_data
from mujoco_warp._src.mujoco_musa.tests.collision_driver_test import CollisionTest
import numpy as np

mjw.init()
rows = []
with ax.ScopedDevice("musa:0"):
    for name in ("box_box_ee", "box_box_ee_deep"):
        cpu, cdata, model, data = musa_test_data.fixture(xml=CollisionTest._FIXTURES[name])
        cd.collision(model, data)
        ax.synchronize()
        row = {"fixture": name, "cpu_contacts": int(cdata.ncon),
               "broadphase": str(model.opt.broadphase), "filter": int(model.opt.broadphase_filter),
               "native_candidates": int(data.ncollision.numpy()[0]),
               "native_contacts": int(data.nacon.numpy()[0]),
               "geom_xpos_max_abs_error": float(np.max(np.abs(data.geom_xpos.numpy()[0]-cdata.geom_xpos))),
               "geom_xmat_max_abs_error": float(np.max(np.abs(data.geom_xmat.numpy()[0].reshape(-1,9)-cdata.geom_xmat)))}
        if row["native_candidates"]:
            row["candidate_pairs"] = data.collision_pair.numpy()[:row["native_candidates"]].tolist()
        rows.append(row)
out = Path(__file__).resolve().parents[1]/"artifacts/collision-stage-diagnosis.json"
out.write_text(json.dumps(rows, indent=2))
print(json.dumps(rows, indent=2))
```

</details>

## scripts/diagnose_g1_pd.py

SHA256：`e22b85ff355ac1b0be9e37b84a5fbb01eb088f234ef4c87bbdbe76c5df3a4bfc`

<details>
<summary>展开完整源码</summary>

```python
"""CPU-only standing diagnostic; fixed targets are not a learned walking policy."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import itertools
import json
from pathlib import Path
import shutil
import time
import mujoco
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);args=p.parse_args()
    out=ROOT/args.out;out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,out/'code.py')
    model=mujoco.MjModel.from_xml_path(str(ROOT/'reference/sources/menagerie/unitree_g1/scene_mjx.xml'))
    cases=list(itertools.product(['stock','unitree12'],[-.04,-.02,0,.02,.04],[0,.02]))
    def evaluate(item):
        index,(gains,ankle,hip)=item;m=copy.copy(model)
        if gains=='unitree12':
            kp=np.array([100,100,100,150,40,40]*2)
            kd=np.array([2,2,2,4,2,2]*2)
            m.actuator_gainprm[:12,0]=kp;m.actuator_biasprm[:12,1]=-kp
            for i in range(12):m.dof_damping[m.jnt_dofadr[m.actuator_trnid[i,0]]]=kd[i]
        d=mujoco.MjData(m);mujoco.mj_resetDataKeyframe(m,d,0)
        d.ctrl[[4,10]]+=ankle;d.ctrl[[0,6]]+=hip
        qpos=[];started=time.perf_counter();healthy=True
        for step in range(round(10/(5*m.opt.timestep))):
            mujoco.mj_step(m,d,nstep=5);q=d.qpos.copy();qpos.append(q)
            up=1-2*(q[4]**2+q[5]**2)
            healthy=bool(np.isfinite(q).all() and .45<q[2]<1.3 and up>.7)
            if not healthy:break
        np.savez_compressed(out/f'case-{index:02d}.npz',qpos=qpos,ctrl=d.ctrl.copy())
        return {'case':index,'gains':gains,'ankle_pitch_bias':ankle,'hip_pitch_bias':hip,
                'seconds':len(qpos)*5*m.opt.timestep,'healthy_at_end':healthy,
                'final_x':float(d.qpos[0]),'final_height':float(d.qpos[2]),'final_upright':float(up),
                'wall_seconds':time.perf_counter()-started,'controller':'constant joint position targets',
                'physics':'CPU MuJoCo','learned_walking':False}
    with ThreadPoolExecutor(max_workers=8) as pool:rows=list(pool.map(evaluate,enumerate(cases)))
    (out/'result.json').write_text(json.dumps({'purpose':'Standing/control conditioning, not learning or walking acceptance',
                                              'mujoco':mujoco.__version__,'rows':rows},indent=2))
    print(json.dumps(sorted(rows,key=lambda r:(r['seconds'],r['final_upright']),reverse=True)[:8],indent=2))

if __name__=='__main__':main()
```

</details>

## scripts/doctor.py

SHA256：`941f7af82eefd635a3ddb584f159a1663a31f252510dc26d0456a8417836531a`

<details>
<summary>展开完整源码</summary>

```python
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
```

</details>

## scripts/download_source_archives.py

SHA256：`4b822438eea2869d88dcb4367cd8b49ca925734866cefce1e03b002d6a027dba`

<details>
<summary>展开完整源码</summary>

```python
"""Keep the original official archives too, without touching extracted sources."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import urllib.request

root=Path(__file__).resolve().parents[1]
lock=json.loads((root/'packaging/source-lock.json').read_text())
dest=root/'source-archives';dest.mkdir(exist_ok=True)

def download(repo):
    url=f"https://codeload.github.com/MooreThreads/{repo['name']}/tar.gz/{repo['commit']}"
    path=dest/f"{repo['name']}-{repo['commit']}.tar.gz"
    if path.is_file():
        data=path.read_bytes()
    else:
        with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'GPUFree-Robotics-Lab'}),timeout=90) as response:data=response.read()
    digest=hashlib.sha256(data).hexdigest()
    assert digest==repo['archive_sha256'],repo['name']
    if not path.exists():path.write_bytes(data)
    return {'name':repo['name'],'file':str(path.relative_to(root)),'sha256':digest,'bytes':len(data),'url':url}

with ThreadPoolExecutor(max_workers=3) as pool:rows=list(pool.map(download,lock['repositories']))
(dest/'manifest.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(rows,indent=2))
```

</details>

## scripts/egl_probe.py

SHA256：`38ee76653e5a696e80abc428632fdf431380e649b8306c16afa600942a111e7e`

<details>
<summary>展开完整源码</summary>

```python
#!/usr/bin/env python3
import json
from pathlib import Path
import imageio.v2 as imageio
import mujoco
from OpenGL.GL import glGetString, GL_VENDOR, GL_RENDERER, GL_VERSION

root = Path(__file__).resolve().parents[1]
model = mujoco.MjModel.from_xml_string('<mujoco><visual><global offwidth="960" offheight="540"/></visual><worldbody><light pos="0 0 3"/><geom type="plane" size="2 2 .1" rgba=".2 .3 .4 1"/><body pos="0 0 .3"><geom type="box" size=".2 .2 .2" rgba="1 .5 .1 1"/></body></worldbody></mujoco>')
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
renderer = mujoco.Renderer(model, height=540, width=960)
renderer.update_scene(data)
pixels = renderer.render()
report = {name: (glGetString(code) or b"unknown").decode() for name, code in [("vendor", GL_VENDOR), ("renderer", GL_RENDERER), ("version", GL_VERSION)]}
report.update({"shape": list(pixels.shape), "pixel_std": float(pixels.std())})
imageio.imwrite(root / "artifacts/egl-probe.png", pixels)
(root / "artifacts/egl-probe.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
renderer.close()
```

</details>

## scripts/env.sh

SHA256：`f6ea2fd16575327816ada9e299ba28d6933f5863ae5f73560d1d3a74655978b3`

<details>
<summary>展开完整源码</summary>

```bash
#!/usr/bin/env bash
export GPUFREE_MUSA_LAB="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export GPUFREE_REFERENCE_LAB="${GPUFREE_REFERENCE_LAB:-$GPUFREE_MUSA_LAB/reference}"
export MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
export PATH="$GPUFREE_MUSA_LAB/.venv/bin:$MUSA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$GPUFREE_MUSA_LAB/sysroot/usr/lib/x86_64-linux-gnu:$MUSA_HOME/lib:$MUSA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$GPUFREE_MUSA_LAB/sources/mujoco_warp_musa_c:$GPUFREE_MUSA_LAB/sources/mujoco_warp_musa_c/dependencies/mujoco-musa/dependencies/axinfra:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export LP_NUM_THREADS=4
export MUJOCO_GL=osmesa

export PYTHONFAULTHANDLER=1
```

</details>

## scripts/export_article.py

SHA256：`43a6c3ff456028eb124b8fd28e912e0a6ef0cbe87e92fbfdd3a77536310f61ee`

<details>
<summary>展开完整源码</summary>

```python
#!/usr/bin/env python3
"""Export the article with embedded local figures for offline reading."""
import base64
import argparse
import mimetypes
import hashlib
import html
import json
from pathlib import Path
import re
import mistune

root = Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--input',default='docs/article.md');p.add_argument('--output')
p.add_argument('--videos-manifest',help='Turn all linked round posters into video players using this manifest')
p.add_argument('--embed-videos',action='store_true',help='Embed checked local MP4 bytes instead of streaming the release URLs')
p.add_argument('--include-source',action='store_true',help='Append every checksummed project source file in expandable sections')
args=p.parse_args()
source=(root/args.input).resolve();destination=(root/args.output).resolve() if args.output else source.with_suffix('.html')
assert source.is_relative_to(root) and destination.is_relative_to(root)
markdown = source.read_text()
def embed(match):
    caption, relative = match.groups()
    path = (source.parent / relative).resolve()
    assert path.is_relative_to(root)
    encoded = base64.b64encode(path.read_bytes()).decode()
    return f"![{caption}](data:{mimetypes.guess_type(path.name)[0] or 'image/png'};base64,{encoded})"
markdown = re.sub(r"!\[([^]]*)\]\(([^)]+)\)", embed, markdown)
render = mistune.create_markdown(plugins=["table"])
body = render(markdown)
if args.videos_manifest:
    manifest=json.loads((root/args.videos_manifest).read_text())
    for item in manifest['videos']:
        path=(root/item['video_path']).resolve();poster=(root/item['poster_path']).resolve()
        assert path.is_relative_to(root) and poster.is_relative_to(root)
        video=item['download_url']
        if args.embed_videos:
            blob=path.read_bytes();assert hashlib.sha256(blob).hexdigest()==item['video_sha256']
            video='data:video/mp4;base64,'+base64.b64encode(blob).decode()
        thumb='data:image/jpeg;base64,'+base64.b64encode(poster.read_bytes()).decode()
        url=html.escape(item['download_url'],quote=True)
        pattern=r'<a href="'+re.escape(url)+r'"><img [^>]+></a>'
        widget=('<figure><video controls playsinline preload="metadata" poster="'+thumb+'" src="'+html.escape(video,quote=True)+'"></video>'
                '<figcaption>'+html.escape(item['caption'])+' · <a href="'+url+'">单独下载本轮视频</a></figcaption></figure>')
        body,count=re.subn(pattern,lambda match:widget,body)
        assert count==1,('Article must link every manifest video exactly once',item['id'],count)
if args.include_source:
    catalog=json.loads((root/'docs/source-catalog.json').read_text())
    body+='<h2 id="source-files">源码全文 · 按文件展开</h2><p>下列文件逐一核对 SHA256；固定第三方原生实现及模型见文末的完整源码下载包。</p>'
    for item in catalog['files']:
        path=(root/item['path']).resolve();assert path.is_relative_to(root)
        blob=path.read_bytes();assert hashlib.sha256(blob).hexdigest()==item['sha256'],('Source differs from catalog',item['path'])
        body+='<details><summary>'+html.escape(item['path'])+'</summary><p>SHA256：<code>'+item['sha256']+'</code></p><pre><code>'+html.escape(blob.decode())+'</code></pre></details>'
page = '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GPUFree 浏览器机器人实验</title><style>body{margin:0;background:#f4f7fa;color:#172a3b;font:17px/1.85 system-ui,sans-serif}main{max-width:940px;margin:auto;background:white;padding:36px 42px}header{color:#087f8c;font-weight:800;font-size:26px}h1{line-height:1.35;font-size:35px}h2{font-size:25px;margin-top:42px;color:#0f5362}a{color:#076b99}img{max-width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:15px;display:block;overflow:auto}td,th{padding:10px 12px;border:1px solid #dce4ec;text-align:left}th{background:#edf4f7}pre{overflow:auto;padding:18px;background:#0e2031;color:#deedf9;border-radius:8px;font-size:14px;line-height:1.55}code{font-family:ui-monospace,monospace;font-size:.88em}@media(max-width:650px){main{padding:22px 16px}h1{font-size:28px}}</style></head><body><main><header>GPUFree 算力自由 · Robotics Lab</header>'''+body+'''</main></body></html>'''
page=page.replace('</style>','video{width:100%;height:auto;background:#08141e}figure{margin:24px 0}figcaption{font-size:14px;color:#536878}figcaption,p{overflow-wrap:anywhere}details{margin:14px 0;border:1px solid #dce4ec;padding:12px;border-radius:8px}summary{cursor:pointer;font-weight:650;overflow-wrap:anywhere}</style>')
destination.parent.mkdir(parents=True,exist_ok=True);destination.write_text(page)
print("Exported self-contained article HTML:",destination.name)
```

</details>

## scripts/export_source_catalog.py

SHA256：`3ae44df850d9010362864f0acd9a2825b11b45f633059790e715ba1ad47069f3`

<details>
<summary>展开完整源码</summary>

```python
"""Publish a complete, checksummed view of project-owned source/config files."""
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]

def source_paths():
    paths=set()
    for directory in ['scripts','packaging']:
        for p in (ROOT/directory).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc':paths.add(p)
    paths.update(ROOT.glob('requirements*.txt'))
    paths.update(p for p in ROOT.glob('*.ipynb') if '.executed.' not in p.name and '.quick.' not in p.name)
    return sorted(paths)

def main():
    entries=[];parts=['# GPUFree Robotics Lab：项目源码全文\n',
        '本附录逐文件展示项目脚本、笔记本、构建配置、补丁和依赖锁。固定的 MooreThreads/axInfra 原生源码与 G1 模型另随完整源码包提供；厂商 SDK/Torch 仍由匹配的 GPUFree 基础镜像提供。\n']
    for p in source_paths():
        text=p.read_text();relative=str(p.relative_to(ROOT));sha=hashlib.sha256(p.read_bytes()).hexdigest()
        language='python' if p.suffix=='.py' else 'bash' if p.suffix=='.sh' else 'json' if p.suffix in ('.json','.ipynb') else 'diff' if p.suffix=='.patch' else 'text'
        entries.append({'path':relative,'bytes':p.stat().st_size,'sha256':sha,'language':language})
        fence='`'*max(3,max((len(x) for x in re.findall(r'`+',text)),default=0)+1)
        parts.append(f'## {relative}\n\nSHA256：`{sha}`\n\n<details>\n<summary>展开完整源码</summary>\n\n{fence}{language}\n{text.rstrip()}\n{fence}\n\n</details>\n')
    (ROOT/'docs/source-catalog.json').write_text(json.dumps({'scope':'All project scripts, notebooks, build configuration, patches and dependency locks; upstream implementation is in the source archive.','training_baseline':'v0.1.0','files':entries},indent=2))
    (ROOT/'docs/full-source.md').write_text('\n'.join(parts))
    print('Exported full project source:',len(entries),'files')

if __name__=='__main__':main()
```

</details>

## scripts/fetch_g1_reference.py

SHA256：`d983379b20e219e148b3a6815b6f1d1f209435b2b3bad1f671c52964a5c4c120`

<details>
<summary>展开完整源码</summary>

```python
"""Download the separately identified official G1 walking reference."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--without-policy',action='store_true');args=p.parse_args()
    lock=json.loads((ROOT/'packaging/playground-g1.lock.json').read_text())
    out=ROOT/'reference/playground-g1';out.mkdir(parents=True,exist_ok=True)
    def fetch(item):
        path=out/Path(item['path']).name
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
                raise RuntimeError(f'Refusing modified reference: {path.name}')
            return
        with urllib.request.urlopen(item['url'],timeout=90) as response:blob=response.read()
        if len(blob)!=item['bytes'] or hashlib.sha256(blob).hexdigest()!=item['sha256']:
            raise RuntimeError(f'Reference SHA256 differs: {path.name}')
        temporary=path.with_name(path.name+'.download');temporary.write_bytes(blob);temporary.replace(path)
    selected=[item for item in lock['files'] if not (args.without_policy and item['path'].endswith('.onnx'))]
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(fetch,selected))
    (out/'reference.lock.json').write_text(json.dumps(lock,indent=2))
    print('Official G1 model/source verified; pretrained policy download skipped.' if args.without_policy else 'Official pretrained G1 reference verified. It is not a locally trained policy.')

if __name__=='__main__':main()
```

</details>

## scripts/fetch_model.py

SHA256：`b9bdf31be3fa5ef5b277a0f2a5b48cce178d2470be1d4f3d14b513c5a687b2f3`

<details>
<summary>展开完整源码</summary>

```python
"""Fetch the official G1 model from the checked-in immutable SHA256 lock."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def main():
    lock = json.loads((ROOT / 'packaging/model.lock.json').read_text())
    base = ROOT / 'reference/sources/menagerie'
    revision = lock['revision']
    if len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision):
        raise ValueError('An immutable Git commit is required')

    def fetch(item):
        relative = Path(item['path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe model path')
        dest = base / relative
        if dest.exists():
            if hashlib.sha256(dest.read_bytes()).hexdigest() != item['sha256']:
                raise RuntimeError(f'Refusing to overwrite modified model: {relative}')
            return
        url = f'https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{revision}/{relative.as_posix()}'
        for attempt in range(3):
            try:
                request = urllib.request.Request(url, headers={'User-Agent':'GPUFree-Robotics-Lab'})
                with urllib.request.urlopen(request, timeout=60) as response:
                    blob = response.read()
                if len(blob) != item['bytes'] or hashlib.sha256(blob).hexdigest() != item['sha256']:
                    raise RuntimeError(f'Model digest mismatch: {relative}')
                dest.parent.mkdir(parents=True, exist_ok=True)
                temporary = dest.with_name(dest.name + '.download')
                temporary.write_bytes(blob)
                temporary.replace(dest)
                return
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, lock['files']))
    print(f'GPUFree: fetched/verified {len(lock["files"])} G1 files at {revision}')


if __name__ == '__main__':
    main()
```

</details>

## scripts/fetch_vendor.py

SHA256：`f7825efc8aa2f22a6d72308a526d8a11f3847e50acddc6e30d78317db458baef`

<details>
<summary>展开完整源码</summary>

```python
#!/usr/bin/env python3
"""Retrieve the official pinned MUSA implementation and both submodules."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import tarfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "artifacts").mkdir(parents=True, exist_ok=True)
lock = json.loads((ROOT / "packaging/source-lock.json").read_text())


def download(repo):
    url = f"https://codeload.github.com/MooreThreads/{repo['name']}/tar.gz/{repo['commit']}"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent":"GPUFree-Robotics-Lab"}), timeout=90) as response:
                blob = response.read()
            expected=repo.get("archive_sha256")
            if expected and hashlib.sha256(blob).hexdigest()!=expected:
                raise RuntimeError("Official archive SHA256 differs from the recorded lock")
            print(f"Downloaded {repo['name']}: {len(blob)} bytes", flush=True)
            return repo, blob
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)


with ThreadPoolExecutor(max_workers=3) as pool:
    archives = list(pool.map(download, lock["repositories"]))
manifest = []
for repo, blob in archives:
    dest = ROOT / repo["path"]
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as archive:
        prefix = repo["name"] + "-" + repo["commit"]
        for member in archive.getmembers():
            parts = Path(member.name).parts
            assert parts[0] == prefix and ".." not in parts
            if len(parts) == 1:
                continue
            assert member.isfile() or member.isdir(), member.name
            member.name = str(Path(*parts[1:]))
            if hasattr(tarfile, "data_filter"):
                archive.extract(member, dest, filter="data")
            else:
                archive.extract(member, dest)
    manifest.append({**repo, "archive_url": f"https://codeload.github.com/MooreThreads/{repo['name']}/tar.gz/{repo['commit']}", "archive_sha256":hashlib.sha256(blob).hexdigest(),"archive_bytes":len(blob)})
(ROOT / "artifacts/source-download.json").write_text(json.dumps(manifest,indent=2))
print("Official source and pinned submodules extracted", flush=True)
```

</details>

## scripts/g1_cpu_env.py

SHA256：`ed24f34f3c95a737dd24dc6068c0e35dd308dcef271e03b0b3cc806aacff4ce5`

<details>
<summary>展开完整源码</summary>

```python
"""Persistent CPU MuJoCo rollout states; PPO inference/backprop remain on MUSA.

This backend never labels CPU integration as GPU physics. Each worker advances
its own MjData via the C nstep loop while sharing a read-only MjModel.
"""
from concurrent.futures import ThreadPoolExecutor
import time
from gymnasium import spaces
import mujoco
import numpy as np
import torch
from stable_baselines3.common.vec_env import VecEnv
from g1_scratch_recipe import load_task_model,select_observation,task_reward,recipe_rules

class G1CpuEnv(VecEnv):
    def __init__(self,worlds=128,speed=.4,residual_scale=.5,random_init=.005,scratch=True,recipe='legged12-v1'):
        if not scratch:raise ValueError('CPU rollout experiment is restricted to random-initialized policies')
        self.task='g1';self.render_mode=None;self.recipe=recipe;self.speed=speed;self.scratch=True;self.actor=None
        self.scale=.5 if recipe.startswith('legged12-') else residual_scale
        self.random_init=random_init;self.rng=np.random.default_rng(42)
        self.model,initial=load_task_model(recipe);m=self.model
        self.initial_qpos=initial.qpos.copy();self.initial_ctrl=initial.ctrl.copy();self.frame_skip=round(.02/m.opt.timestep)
        self.datas=[mujoco.MjData(m) for _ in range(worlds)]
        self.workers=min(worlds,16);self.pool=ThreadPoolExecutor(max_workers=self.workers)
        self.home=torch.tensor(self.initial_qpos,dtype=torch.float32);self.home_ctrl=torch.tensor(self.initial_ctrl,dtype=torch.float32)
        self.imu=m.site('imu_in_pelvis').id;self.feet=[m.site('left_foot').id,m.site('right_foot').id]
        self.linadr=int(m.sensor_adr[m.sensor('local_linvel_pelvis').id]);self.gyroadr=int(m.sensor_adr[m.sensor('gyro_pelvis').id])
        self._qp=np.empty((worlds,m.nq),np.float32);self._qv=np.empty((worlds,m.nv),np.float32)
        self._sites=np.empty((worlds,m.nsite,3),np.float32);self._rot=np.empty((worlds,3,3),np.float32)
        self._sensor=np.empty((worlds,m.nsensordata),np.float32);self._ctrl=np.empty((worlds,m.nu),np.float32)
        self.qpos=torch.from_numpy(self._qp);self.qvel=torch.from_numpy(self._qv);self.sites=torch.from_numpy(self._sites);self.ctrl=torch.from_numpy(self._ctrl)
        self.last_actions=np.zeros((worlds,29),np.float32);self.last_residual=np.zeros((worlds,12),np.float32)
        self.phase=np.tile(np.array([0,np.pi],np.float32),(worlds,1));self.commands=np.tile(np.array([speed,0,0],np.float32),(worlds,1))
        self.lengths=np.zeros(worlds,np.int64);self.returns=np.zeros(worlds,np.float64);self.support=np.zeros(worlds,np.int32);self.alternations=np.zeros(worlds,np.int32)
        self.previous_feet=np.zeros((worlds,2,3),np.float32)
        self.air_time=np.zeros((worlds,2),np.float32);self.rules=recipe_rules(recipe)
        self.action_count=12;self.observation_count=50 if recipe.startswith('legged12-') else 103
        self.actions=np.zeros((worlds,12),np.float32);self.clear_profile()
        super().__init__(worlds,spaces.Box(-np.inf,np.inf,(self.observation_count,),np.float32),spaces.Box(-1,1,(12,),np.float32))

    def clear_profile(self):
        self.profile={'vector_steps':0,'cpu_physics_dispatch_s':0.,'observation_reward_reset_s':0.,'total_vecenv_step_s':0.,'cpu_workers':self.workers}

    def refresh(self):
        for i,d in enumerate(self.datas):
            self._qp[i]=d.qpos;self._qv[i]=d.qvel;self._sites[i]=d.site_xpos
            self._rot[i]=d.site_xmat[self.imu].reshape(3,3);self._sensor[i]=d.sensordata;self._ctrl[i]=d.ctrl

    def observation_numpy(self):
        obs=np.concatenate([self._sensor[:,self.linadr:self.linadr+3],self._sensor[:,self.gyroadr:self.gyroadr+3],
                            -self._rot[:,2,:],self.commands,self._qp[:,7:]-self.initial_qpos[7:],self._qv[:,6:],
                            self.last_actions,np.cos(self.phase),np.sin(self.phase)],axis=1).astype(np.float32)
        obs[:,3:6]*=.25;obs[:,41:70]*=.05
        return select_observation(obs,np) if self.recipe.startswith('legged12-') else obs

    def simulation_times(self):return np.array([d.time for d in self.datas])

    def reset_selected(self,selected):
        selected=np.asarray(selected,dtype=bool);indices=np.flatnonzero(selected)
        if not len(indices):return
        noise=self.rng.uniform(-self.random_init,self.random_init,(len(indices),self.model.nq));noise[:,:7]=0
        for j,i in enumerate(indices):
            d=self.datas[i];mujoco.mj_resetData(self.model,d);d.qpos[:]=self.initial_qpos+noise[j];d.qvel[:]=0;d.ctrl[:]=self.initial_ctrl
            mujoco.mj_forward(self.model,d)
        self.last_actions[selected]=0;self.last_residual[selected]=0;self.phase[selected]=[0,np.pi]
        self.lengths[selected]=0;self.returns[selected]=0;self.support[selected]=0;self.alternations[selected]=0
        self.refresh()
        self.previous_feet[selected]=self._sites[selected][:,self.feet,:]
        self.air_time[selected]=0

    def reset(self):
        if self._seeds[0] is not None:self.rng=np.random.default_rng(self._seeds[0])
        self.reset_selected(np.ones(self.num_envs,dtype=bool));self._reset_seeds();self._reset_options()
        return self.observation_numpy()

    def step_async(self,actions):self.actions=np.asarray(actions,np.float32)

    def step_wait(self):
        started=time.perf_counter();residual=np.clip(self.actions,-1,1)
        action=np.zeros((self.num_envs,29),np.float32);action[:,:12]=(self.scale/.5)*residual
        controls=np.clip(self.initial_ctrl+.5*action,self.model.actuator_ctrlrange[:,0],self.model.actuator_ctrlrange[:,1])
        previous_time=np.array([d.time for d in self.datas])
        def advance(i):
            self.datas[i].ctrl[:]=controls[i]
            mujoco.mj_step(self.model,self.datas[i],nstep=self.frame_skip)
        physics_started=time.perf_counter();list(self.pool.map(advance,range(self.num_envs)));physics_finished=time.perf_counter()
        self.refresh();q=self._qp;v=self._qv;up=1-2*(q[:,4]**2+q[:,5]**2)
        healthy=np.isfinite(q).all(1)&np.isfinite(v).all(1)&(q[:,2]>.45)&(q[:,2]<1.3)&(up>.7)
        time_valid=np.abs(np.array([d.time for d in self.datas])-previous_time-.02)<1e-9
        healthy&=time_valid
        foot=self._sites[:,self.feet,:];diff=foot[:,0,2]-foot[:,1,2];support=np.where(diff>.015,1,np.where(diff<-.015,-1,0))
        self.alternations+=((support!=0)&(self.support!=0)&(support!=self.support));self.support=np.where(support!=0,support,self.support)
        velocity=self._sensor[:,self.linadr:self.linadr+3];gyro=self._sensor[:,self.gyroadr:self.gyroadr+3]
        if self.recipe.startswith('legged12-'):
            self.air_time+=.02;contact=foot[:,:,2]<.01
            landing=np.clip(self.air_time-.1,0,.4)*contact
            rewards=task_reward(q,v,velocity,gyro,foot,self.phase,self.initial_qpos,self.speed,healthy,np,self.recipe,(foot-self.previous_feet)/.02,landing)
            self.air_time[contact]=0
            self.previous_feet[:]=foot
        else:
            rewards=(1+2*np.exp(-(velocity[:,0]-self.speed)**2/.04)+.5*np.exp(-gyro[:,2]**2/.25)-2*(1-up)
                     -.5*(velocity[:,1:]**2).sum(1)-.1*(gyro[:,:2]**2).sum(1)-.02*(residual**2).sum(1)
                     -.02*((residual-self.last_residual)**2).sum(1)-5*(~healthy))
            desired=.035+.07*np.maximum(np.sin(self.phase),0)
            rewards+=.75*np.exp(-((foot[:,:,2]-desired)**2).sum(1)/.005)*(self.speed>.05)
            rewards-=.5*((q[:,[8,9,14,15]]-self.initial_qpos[[8,9,14,15]])**2).sum(1)+5*(q[:,2]-.75)**2
        self.last_actions[:]=action;self.last_residual[:]=residual;self.phase[:]=(self.phase+2*np.pi*self.rules['phase_hz']*.02+np.pi)%(2*np.pi)-np.pi
        self.lengths+=1;self.returns+=rewards;terminated=~healthy;truncated=self.lengths>=500;done=terminated|truncated
        obs=self.observation_numpy();infos=[]
        for i in range(self.num_envs):
            info={'TimeLimit.truncated':bool(truncated[i] and not terminated[i]),'physics':'CPU MuJoCo'}
            if done[i]:info.update(terminal_observation=obs[i].copy(),terminal_qpos=q[i].copy(),terminal_qvel=v[i].copy(),
                                   terminal_ctrl=self._ctrl[i].copy(),terminal_feet=foot[i].copy(),
                                   terminal_simulation_time=float(self.datas[i].time),
                                   episode={'r':float(self.returns[i]),'l':int(self.lengths[i])},forward_distance_m=float(q[i,0]),
                                   fell=bool(terminated[i]),foot_alternations=int(self.alternations[i]))
            infos.append(info)
        if done.any():self.reset_selected(done);obs=self.observation_numpy()
        finished=time.perf_counter();self.profile['vector_steps']+=1
        self.profile['cpu_physics_dispatch_s']+=physics_finished-physics_started
        self.profile['observation_reward_reset_s']+=finished-physics_finished
        self.profile['total_vecenv_step_s']+=finished-started
        return obs,rewards.astype(np.float32),done,infos

    def get_attr(self,name,indices=None):return [getattr(self,name) for _ in self._get_indices(indices)]
    def set_attr(self,name,value,indices=None):setattr(self,name,value)
    def env_method(self,method_name,*args,indices=None,**kwargs):return [getattr(self,method_name)(*args,**kwargs) for _ in self._get_indices(indices)]
    def env_is_wrapped(self,wrapper_class,indices=None):return [False for _ in self._get_indices(indices)]
    def close(self):self.pool.shutdown(wait=True)
```

</details>

## scripts/g1_cpu_policy_probe.py

SHA256：`48f8e0144d1420d0ae484f68f03f210a46eaa7d6e883644d3ffff967bb6e4da8`

<details>
<summary>展开完整源码</summary>

```python
"""Fast diagnostic rollout; explicitly CPU physics, never native acceptance."""
import argparse
import json
from pathlib import Path
import shutil
import torch
import torch_musa
from stable_baselines3 import PPO
from g1_cpu_env import G1CpuEnv
from g1_locomotion_train import evaluate, digest

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--policy',required=True);parser.add_argument('--out',required=True)
    parser.add_argument('--seed',type=int,default=20261201)
    a=parser.parse_args();checkpoint=ROOT/a.policy
    args=json.loads((checkpoint.parent/'arguments.json').read_text())
    assert args['mode']=='scratch'
    out=ROOT/a.out;out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,out/'probe-code.py')
    torch.set_num_threads(1)
    env=G1CpuEnv(worlds=10,recipe=args['recipe'],speed=args.get('speed',.4))
    model=PPO.load(checkpoint,env=env,device='musa')
    episodes=evaluate(model,env,out,'probe',seed=a.seed)
    result={'physics':'CPU MuJoCo; diagnostic only','native_musa_acceptance':False,
            'episodes':episodes,'policy_state_sha256':digest(model.policy),
            'walking_10s_episodes_passed':sum(r['walking_10s_passed'] for r in episodes)}
    (out/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True);env.close()

if __name__=='__main__':main()
```

</details>

## scripts/g1_horizon_probe.py

SHA256：`e3a5b219bcc92e236d0d5cd810db8a664c456e0309cd9972ce20663c4a478782`

<details>
<summary>展开完整源码</summary>

```python
"""Measure why an untrained G1 episode ends; never extend it after falling."""
import argparse
import json
from pathlib import Path
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--backend', choices=['cpu','musa'], required=True)
    p.add_argument('--seconds', type=float, default=10)
    p.add_argument('--out', required=True)
    a=p.parse_args()
    out=ROOT/a.out;out.mkdir(parents=True,exist_ok=False)
    rows=[];trajectory=[];started=time.perf_counter()
    if a.backend=='cpu':
        import mujoco
        path=ROOT/'reference/sources/menagerie/unitree_g1/scene_mjx.xml'
        m=mujoco.MjModel.from_xml_path(str(path));d=mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m,d,0)
        dt=m.opt.timestep*5
        for i in range(round(a.seconds/dt)):
            for _ in range(5):mujoco.mj_step(m,d)
            q=d.qpos.copy();trajectory.append(q)
            up=1-2*(q[4]**2+q[5]**2)
            healthy=bool(np.isfinite(q).all() and .45<q[2]<1.3 and up>.3)
            rows.append({'seconds':(i+1)*dt,'x':float(q[0]),'height':float(q[2]),'upright':float(up),'healthy':healthy})
            if not healthy:break
    else:
        import torch
        import torch_musa
        from native_vecenv import NativeMusaVecEnv
        torch.set_num_threads(1)
        env=NativeMusaVecEnv('g1',1)
        env.seed(777);env.reset();dt=env.frame_skip*env.model.opt.timestep
        for i in range(round(a.seconds/dt)):
            _,_,done,info=env.step(np.zeros((1,29),np.float32))
            q=info[0]['terminal_qpos'] if done[0] else env.qpos[0].cpu().numpy().copy()
            trajectory.append(q);up=1-2*(q[4]**2+q[5]**2)
            rows.append({'seconds':(i+1)*dt,'x':float(q[0]),'height':float(q[2]),'upright':float(up),'healthy':bool(not done[0])})
            if done[0]:break
        env.close()
    np.savez_compressed(out/'trajectory.npz',qpos=trajectory)
    result={'backend':a.backend,'controller':'fixed home position targets; no trained policy',
            'requested_seconds':a.seconds,'completed_seconds':rows[-1]['seconds'],
            'walking_learned':False,'terminated':not rows[-1]['healthy'],
            'wall_seconds':time.perf_counter()-started,'samples':rows}
    (out/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='samples'}),flush=True)

if __name__=='__main__':main()
```

</details>

## scripts/g1_locomotion_env.py

SHA256：`b2651473036321be0567a6995c4643cadfde5d155e842a4d34175d2d39e7ff04`

<details>
<summary>展开完整源码</summary>

```python
"""Native MUSA locomotion with separate random-policy and frozen-actor modes.

Scratch mode does not instantiate or load ReferenceActor. Fine-tune mode keeps
the official actor and learns a residual; that mode cannot meet the scratch goal.
"""
import time
import axinfra as ax
from gymnasium import spaces
import mujoco_warp.musa_api as mjw
import numpy as np
import torch
import torch_musa
from stable_baselines3.common.vec_env import VecEnv
from g1_reference_check import load_reference_model,ReferenceActor
from native_vecenv import NativeMusaVecEnv
from g1_scratch_recipe import load_task_model,select_observation,task_reward,recipe_rules


class G1WalkEnv(NativeMusaVecEnv):
    def __init__(self,worlds=128,speed=.4,residual_scale=.05,random_init=.005,scratch=False,recipe='legacy'):
        self.task='g1';self.render_mode=None;self.speed=speed;self.scale=residual_scale
        self.random_init=random_init;self.scratch=scratch;self.recipe=recipe;self.rng=np.random.default_rng(42)
        if recipe!='legacy' and not scratch:raise ValueError('Scratch recipes never load a pretrained actor')
        if recipe.startswith('legged12-'):self.scale=.5
        torch.zeros(1,device='musa');torch.musa.synchronize();mjw.init()
        self.model,initial=load_task_model(recipe);self.frame_skip=round(.02/self.model.opt.timestep)
        self.initial_qpos=initial.qpos.copy();self.initial_ctrl=initial.ctrl.copy()
        self.actor=None if scratch else ReferenceActor().to('musa')
        with ax.ScopedDevice('musa:0'):
            self.m=mjw.put_model(self.model);self.m.opt.gpufree_host_early_exit=False
            self.d=mjw.put_data(self.model,initial,nworld=worlds,nconmax=128,njmax=512)
            self.qpos=ax.to_torch(self.d.qpos);self.qvel=ax.to_torch(self.d.qvel);self.ctrl=ax.to_torch(self.d.ctrl)
            self.times=ax.to_torch(self.d.time)
            self.sensors=ax.to_torch(self.d.sensordata);self.sites=ax.to_torch(self.d.site_xpos)
            self.rotations=ax.to_torch(self.d.site_xmat)
        self.imu=self.model.site('imu_in_pelvis').id
        self.feet=[self.model.site('left_foot').id,self.model.site('right_foot').id]
        self.linadr=int(self.model.sensor_adr[self.model.sensor('local_linvel_pelvis').id])
        self.gyroadr=int(self.model.sensor_adr[self.model.sensor('gyro_pelvis').id])
        self.home=torch.tensor(initial.qpos,device='musa',dtype=torch.float32)
        self.home_ctrl=torch.tensor(initial.ctrl,device='musa',dtype=torch.float32)
        self.low=torch.tensor(self.model.actuator_ctrlrange[:,0],device='musa',dtype=torch.float32)
        self.high=torch.tensor(self.model.actuator_ctrlrange[:,1],device='musa',dtype=torch.float32)
        self.commands=torch.tensor([speed,0,0],device='musa',dtype=torch.float32).repeat(worlds,1)
        self.phase=torch.tensor([0,np.pi],device='musa',dtype=torch.float32).repeat(worlds,1)
        self.action_count=12 if scratch else 29
        self.last_actions=torch.zeros((worlds,29),device='musa')
        self.last_residual=torch.zeros((worlds,self.action_count),device='musa')
        self.support=torch.zeros(worlds,device='musa',dtype=torch.int32)
        self.alternations=torch.zeros(worlds,device='musa',dtype=torch.int32)
        self.previous_feet=torch.zeros((worlds,2,3),device='musa')
        self.air_time=torch.zeros((worlds,2),device='musa');self.rules=recipe_rules(recipe)
        self.lengths=np.zeros(worlds,np.int64);self.returns=np.zeros(worlds,np.float64)
        self.actions=np.zeros((worlds,self.action_count),np.float32)
        self.start_x=np.zeros(worlds,np.float64)
        self.graph=None;self.clear_profile()
        self.observation_count=50 if recipe.startswith('legged12-') else 103
        VecEnv.__init__(self,worlds,spaces.Box(-np.inf,np.inf,(self.observation_count,),np.float32),spaces.Box(-1,1,(self.action_count,),np.float32))

    def observation_tensor(self):
        gravity=-self.rotations[:,self.imu,2,:]
        obs=torch.cat([self.sensors[:,self.linadr:self.linadr+3],self.sensors[:,self.gyroadr:self.gyroadr+3],
                          gravity,self.commands,self.qpos[:,7:]-self.home[7:],self.qvel[:,6:],
                          self.last_actions,torch.cos(self.phase),torch.sin(self.phase)],dim=1)
        if self.scratch:
            obs=obs.clone();obs[:,3:6]*=.25;obs[:,41:70]*=.05
        if self.recipe.startswith('legged12-'):obs=select_observation(obs,torch)
        return obs

    def simulation_times(self):return self.times.detach().cpu().numpy().copy()

    def reset_selected(self,selected):
        selected=np.asarray(selected,dtype=bool)
        if not selected.any():return
        mask=torch.tensor(selected,device='musa');torch.musa.synchronize()
        with ax.ScopedDevice('musa:0'):mjw.reset_data(self.m,self.d,reset=ax.from_torch(mask))
        ax.synchronize()
        noise=self.rng.uniform(-self.random_init,self.random_init,(int(selected.sum()),self.model.nq)).astype(np.float32)
        noise[:,:7]=0
        self.qpos[mask]=self.home+torch.from_numpy(noise).to('musa');self.qvel[mask]=0
        self.ctrl[mask]=self.home_ctrl;self.phase[mask]=torch.tensor([0,np.pi],device='musa',dtype=torch.float32)
        self.last_actions[mask]=0;self.last_residual[mask]=0
        self.support[mask]=0;self.alternations[mask]=0
        self.lengths[selected]=0;self.returns[selected]=0;self.start_x[selected]=0
        torch.musa.synchronize()
        with ax.ScopedDevice('musa:0'):mjw.forward(self.m,self.d)
        ax.synchronize()
        self.previous_feet[mask]=self.sites[mask][:,self.feet,:]
        self.air_time[mask]=0

    def step_wait(self):
        started=time.perf_counter();residual=torch.tensor(self.actions,device='musa').clamp(-1,1)
        with torch.no_grad():
            base=torch.zeros((self.num_envs,29),device='musa') if self.scratch else self.actor(self.observation_tensor())
        action=base.clone()
        action[:,:self.action_count]+=(self.scale/.5)*residual
        self.ctrl.copy_((self.home_ctrl+.5*action).clamp(self.low,self.high))
        torch.musa.synchronize();physics_started=time.perf_counter()
        with ax.ScopedDevice('musa:0'):
            for _ in range(self.frame_skip):mjw.step(self.m,self.d)
        ax.synchronize();physics_finished=time.perf_counter()
        upright=1-2*(self.qpos[:,4].square()+self.qpos[:,5].square())
        healthy=torch.isfinite(self.qpos).all(dim=1)&torch.isfinite(self.qvel).all(dim=1)
        healthy=healthy&(self.qpos[:,2]>.45)&(self.qpos[:,2]<1.3)&(upright>.7)
        foot_difference=self.sites[:,self.feet[0],2]-self.sites[:,self.feet[1],2]
        support=torch.where(foot_difference>.015,1,torch.where(foot_difference<-.015,-1,0)).to(torch.int32)
        self.alternations+=((support!=0)&(self.support!=0)&(support!=self.support)).to(torch.int32)
        self.support.copy_(torch.where(support!=0,support,self.support))
        velocity=self.sensors[:,self.linadr:self.linadr+3];gyro=self.sensors[:,self.gyroadr:self.gyroadr+3]
        reward=(1+2*torch.exp(-(velocity[:,0]-self.speed).square()/.04)
                +.5*torch.exp(-gyro[:,2].square()/.25)-2*(1-upright)
                -.5*velocity[:,1:].square().sum(dim=1)-.1*gyro[:,:2].square().sum(dim=1)
                -.02*residual.square().sum(dim=1)-.02*(residual-self.last_residual).square().sum(dim=1)
                -5*(~healthy).float())
        if self.scratch:
            desired=.035+.07*torch.clamp(torch.sin(self.phase),min=0)
            foot_height=self.sites[:,self.feet,2]
            reward+=.75*torch.exp(-(foot_height-desired).square().sum(dim=1)/.005)*(self.speed>.05)
            reward-=.5*(self.qpos[:,[8,9,14,15]]-self.home[[8,9,14,15]]).square().sum(dim=1)
            reward-=5*(self.qpos[:,2]-.75).square()
        if self.recipe.startswith('legged12-'):
            current_feet=self.sites[:,self.feet,:]
            foot_velocity=(current_feet-self.previous_feet)/.02
            self.air_time+=.02;contact=current_feet[:,:,2]<.01
            landing=(self.air_time-.1).clamp(min=0,max=.4)*contact
            reward=task_reward(self.qpos,self.qvel,velocity,gyro,current_feet,self.phase,self.home,self.speed,healthy,torch,self.recipe,foot_velocity,landing)
            self.air_time[contact]=0
            self.previous_feet.copy_(current_feet)
        self.last_actions.copy_(action);self.last_residual.copy_(residual)
        self.phase.copy_((self.phase+2*np.pi*self.rules['phase_hz']*.02+np.pi)%(2*np.pi)-np.pi)
        obs=self.observation_tensor().cpu().numpy().astype(np.float32)
        rewards=reward.cpu().numpy().astype(np.float32);terminated=(~healthy).cpu().numpy()
        self.lengths+=1;self.returns+=rewards;truncated=self.lengths>=500;done=terminated|truncated
        infos=[]
        for i in range(self.num_envs):
            info={'TimeLimit.truncated':bool(truncated[i] and not terminated[i]),'physics':'native MUSA'}
            if done[i]:
                q=self.qpos[i].cpu().numpy().copy()
                info.update(terminal_observation=obs[i].copy(),terminal_qpos=q,
                            terminal_qvel=self.qvel[i].cpu().numpy().copy(),
                            terminal_ctrl=self.ctrl[i].cpu().numpy().copy(),
                            terminal_feet=self.sites[i,self.feet,:].cpu().numpy().copy(),
                            terminal_simulation_time=float(self.times[i].item()),
                            episode={'r':float(self.returns[i]),'l':int(self.lengths[i])},
                            forward_distance_m=float(q[0]-self.start_x[i]),fell=bool(terminated[i]),
                            foot_alternations=int(self.alternations[i].item()))
            infos.append(info)
        reset_started=time.perf_counter();self.reset_selected(done)
        if done.any():obs=self.observation_tensor().cpu().numpy().astype(np.float32)
        finished=time.perf_counter();self.profile['vector_steps']+=1
        self.profile['action_upload_and_control_s']+=physics_started-started
        self.profile['native_dispatch_and_sync_s']+=physics_finished-physics_started
        self.profile['reward_observation_and_download_s']+=reset_started-physics_finished
        self.profile['terminal_reset_s']+=finished-reset_started
        self.profile['total_vecenv_step_s']+=finished-started
        return obs,rewards,done,infos
```

</details>

## scripts/g1_locomotion_evaluate.py

SHA256：`381353f479c36e45ca1b45091bf14121c882260d2fbc11fdf0edd2b30791f953`

<details>
<summary>展开完整源码</summary>

```python
"""Reload the saved residual policy and independently evaluate actual MUSA physics."""
import argparse
import json
from pathlib import Path
import shutil
import mujoco
import numpy as np
import torch
import torch_musa
from stable_baselines3 import PPO
from g1_locomotion_env import G1WalkEnv
from g1_locomotion_train import digest,evaluate,render_trajectory

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--policy',required=True);p.add_argument('--out',required=True)
    p.add_argument('--seed',type=int,default=20261129);p.add_argument('--mode',choices=['fine-tune','scratch'])
    p.add_argument('--recipe',choices=['legacy','legged12-v1','legged12-v2','legged12-v3','legged12-v4'])
    a=p.parse_args();out=ROOT/a.out;out.mkdir(parents=True,exist_ok=False);(out/'code').mkdir()
    for name in ('g1_locomotion_evaluate.py','g1_locomotion_train.py','g1_locomotion_env.py','g1_reference_check.py','g1_scratch_recipe.py','native_smoke.py','native_vecenv.py'):
        shutil.copy2(ROOT/'scripts'/name,out/'code'/name)
    (out/'arguments.json').write_text(json.dumps(vars(a),indent=2))
    previous_file=(ROOT/a.policy).parent/'arguments.json'
    previous=json.loads(previous_file.read_text()) if previous_file.exists() else {}
    mode=a.mode or previous.get('mode','fine-tune');recipe=a.recipe or previous.get('recipe','legacy')
    torch.set_num_threads(1);scratch=mode=='scratch'
    env=G1WalkEnv(worlds=10,speed=previous.get('speed',.4),scratch=scratch,residual_scale=.25 if scratch else .05,recipe=recipe)
    model=PPO.load(ROOT/a.policy,env=env,device='musa')
    cpu_steps=0;original=mujoco.mj_step
    def audit(*args,**kwargs):
        nonlocal cpu_steps
        cpu_steps+=1;return original(*args,**kwargs)
    mujoco.mj_step=audit
    rows=evaluate(model,env,out,'reloaded',seed=a.seed)
    result={'evaluation_seed':a.seed,'episodes':rows,'walking_10s_episodes_passed':sum(r['walking_10s_passed'] for r in rows),
            'saved_policy_state_sha256':digest(model.policy),'reference_actor_sha256':digest(env.actor) if env.actor else None,
            'policy_devices':sorted({str(p.device) for p in model.policy.parameters()}),
            'cpu_mj_step_calls':cpu_steps,'pretrained_base_controller':not scratch,'evaluation_only':True,'mode':mode,'recipe':recipe,
            'gravity':env.model.opt.gravity.tolist(),'root_joint_type':int(env.model.jnt_type[0]),
            'external_force_max_abs':float(np.max(np.abs(env.d.xfrc_applied.numpy())))}
    (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
    render_trajectory(env,out,'reloaded');env.close()

if __name__=='__main__':main()
```

</details>

## scripts/g1_locomotion_train.py

SHA256：`387fe808c5b0c940845d6eee6cd5ebffe10fa5fcc3238c6283e293f359a1203b`

<details>
<summary>展开完整源码</summary>

```python
"""Real PPO on MUSA, with explicit physics backend and initialization provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
import torch_musa
import axinfra as ax
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from g1_locomotion_env import G1WalkEnv
from g1_reference_check import reference_obs

ROOT=Path(__file__).resolve().parents[1]

def digest(module):
    return hashlib.sha256(b''.join(v.detach().cpu().contiguous().numpy().tobytes() for v in module.state_dict().values())).hexdigest()

class Metrics(BaseCallback):
    def __init__(self,out):super().__init__();self.out=out;self.start=time.perf_counter()
    def _on_step(self):return True
    def _on_rollout_end(self):
        episodes=list(self.model.ep_info_buffer)
        row={'steps':self.num_timesteps,'elapsed_seconds':time.perf_counter()-self.start,
             'mean_episode_length':float(np.mean([e['l'] for e in episodes])) if episodes else None,
             'mean_episode_return':float(np.mean([e['r'] for e in episodes])) if episodes else None,
             'optimization_epochs':self.model._n_updates,
             **{k:float(v) for k,v in self.model.logger.name_to_value.items() if k.startswith('train/') and np.isscalar(v)}}
        with (self.out/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        (self.out/'progress.json').write_text(json.dumps(row,indent=2));self.model.save(self.out/'latest-policy')
        from g1_walking_dashboard import build
        build(self.out)
        print(json.dumps(row),flush=True)

def evaluate(model,env,out,label,seed=20261128):
    env.seed(seed);obs=env.reset();rows=[];finished=set();poses=[];feet=[]
    all_poses=[];all_velocities=[];all_controls=[];all_feet=[];all_actions=[];all_done=[];all_times=[]
    for _ in range(500):
        action=np.zeros((env.num_envs,env.action_count),np.float32) if model is None else model.predict(obs,deterministic=True)[0]
        obs,_,done,infos=env.step(action)
        qp=env.qpos.cpu().numpy().copy();qv=env.qvel.cpu().numpy().copy();ctrl=env.ctrl.cpu().numpy().copy()
        fp=env.sites[:,env.feet,:].cpu().numpy().copy()
        clocks=env.simulation_times()
        for i in range(env.num_envs):
            if done[i]:
                qp[i]=infos[i]['terminal_qpos'];qv[i]=infos[i]['terminal_qvel']
                ctrl[i]=infos[i]['terminal_ctrl'];fp[i]=infos[i]['terminal_feet']
                clocks[i]=infos[i]['terminal_simulation_time']
        all_poses.append(qp);all_velocities.append(qv);all_controls.append(ctrl);all_feet.append(fp)
        all_actions.append(action.copy());all_done.append(done.copy())
        all_times.append(clocks)
        q=infos[0]['terminal_qpos'] if done[0] else env.qpos[0].cpu().numpy().copy()
        if 0 not in finished:
            poses.append(q);feet.append(fp[0].copy())
        for i in range(env.num_envs):
            if done[i] and i not in finished:
                info=infos[i];steps=info['episode']['l']
                row={'environment':i,'steps':steps,'seconds':steps*.02,'return':info['episode']['r'],
                     'fell':info['fell'],'forward_distance_m':info['forward_distance_m'],
                     'foot_alternations':info['foot_alternations']}
                row['walking_10s_passed']=bool(steps==500 and not row['fell'] and row['forward_distance_m']>=1 and row['foot_alternations']>=6)
                rows.append(row);finished.add(i)
        if len(finished)==env.num_envs:break
    assert len(rows)==env.num_envs,'Evaluation must retain all requested episodes'
    np.savez_compressed(out/f'{label}-trajectory.npz',qpos=poses,foot_positions=feet)
    np.savez_compressed(out/f'{label}-all-trajectories.npz',qpos=all_poses,qvel=all_velocities,
                        controls=all_controls,foot_positions=all_feet,policy_actions=all_actions,done=all_done,
                        physics_time=all_times,control_dt=.02,seed=seed)
    (out/f'{label}-evaluation.json').write_text(json.dumps(rows,indent=2));print(label,json.dumps(rows),flush=True)
    return rows

def render_trajectory(env,out,label):
    poses=np.load(out/f'{label}-trajectory.npz')['qpos'];m=env.model;d=mujoco.MjData(m)
    m.vis.global_.offwidth=960;m.vis.global_.offheight=540;m.vis.quality.shadowsize=1024
    renderer=mujoco.Renderer(m,height=540,width=960);camera=mujoco.MjvCamera()
    camera.distance=3.2;camera.azimuth=125;camera.elevation=-16
    with imageio.get_writer(out/f'{label}.mp4',fps=25,codec='libx264',macro_block_size=2) as writer:
        for q in poses[::2]:
            d.qpos[:]=q;mujoco.mj_forward(m,d);camera.lookat[:]=[q[0],q[1],.7]
            renderer.update_scene(d,camera=camera);writer.append_data(renderer.render())
    renderer.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--steps',type=int,default=131072)
    p.add_argument('--worlds',type=int,default=128);p.add_argument('--seed',type=int,default=123)
    p.add_argument('--mode',choices=['fine-tune','scratch'],default='fine-tune');p.add_argument('--check',action='store_true')
    p.add_argument('--physics',choices=['musa','cpu'],default='musa')
    p.add_argument('--recipe',choices=['legacy','legged12-v1','legged12-v2','legged12-v3','legged12-v4'],default='legacy')
    p.add_argument('--resume',help='Resume only a recorded checkpoint from this project and the same task mode/recipe')
    p.add_argument('--rollout-steps',type=int,default=128);p.add_argument('--batch-size',type=int,default=512)
    p.add_argument('--epochs',type=int,default=10);p.add_argument('--optimizer',choices=['auto','plain','foreach'],default='auto')
    p.add_argument('--entropy-coef',type=float,default=0.)
    p.add_argument('--speed',type=float,default=.4)
    p.add_argument('--learning-rate',type=float)
    p.add_argument('--reset-log-std',type=float,help='Explicitly reset only exploration noise when resuming an own policy')
    p.add_argument('--defer-render',action='store_true',help='Retain all trajectories; render separately after learning')
    a=p.parse_args();out=ROOT/a.out;out.mkdir(parents=True,exist_ok=False);(out/'code').mkdir()
    for name in ('g1_locomotion_train.py','g1_locomotion_env.py','g1_reference_check.py','native_vecenv.py','native_smoke.py','g1_cpu_env.py','g1_scratch_recipe.py','g1_walking_dashboard.py'):
        shutil.copy2(ROOT/'scripts'/name,out/'code'/name)
    (out/'arguments.json').write_text(json.dumps(vars(a),indent=2))
    lock_source=ROOT/('reference/playground-g1/reference.lock.json' if a.recipe=='legacy' else 'packaging/model.lock.json')
    shutil.copy2(lock_source,out/'upstream.lock.json')
    shutil.copy2(ROOT/'packaging/source-lock.json',out/'native-source.lock.json')
    torch.set_num_threads(1);is_scratch=a.mode=='scratch'
    if a.physics=='cpu' and not is_scratch:raise ValueError('CPU rollout is a separate from-scratch experiment')
    if a.physics=='cpu':
        from g1_cpu_env import G1CpuEnv
        Env=G1CpuEnv
    else:Env=G1WalkEnv
    from g1_scratch_recipe import recipe_rules,select_observation
    (out/'recipe.json').write_text(json.dumps(recipe_rules(a.recipe) if a.recipe.startswith('legged12-') else {'id':'legacy','settings':'See archived environment source'},indent=2))
    env=Env(worlds=a.worlds,speed=a.speed,residual_scale=.25 if is_scratch else .05,scratch=is_scratch,recipe=a.recipe)
    initial=env.reset();cpu=mujoco.MjData(env.model);cpu.qpos[:]=env.qpos[0].cpu().numpy();cpu.qvel[:]=env.qvel[0].cpu().numpy()
    mujoco.mj_forward(env.model,cpu)
    expected=reference_obs(env.model,cpu,np.zeros(29),np.array([0,np.pi]),np.array([a.speed,0,0]))
    expected[12:41]=cpu.qpos[7:]-env.initial_qpos[7:]
    if is_scratch:expected[3:6]*=.25;expected[41:70]*=.05
    if a.recipe.startswith('legged12-'):expected=select_observation(expected[None],np)[0]
    error=float(np.max(np.abs(initial[0]-expected)))
    assert error<1e-4,('Native observation mismatch',error)
    ownership={'observation_initial_cpu_max_error':error,'qpos_pointer_equal':env.qpos.data_ptr()==env.d.qpos.ptr if a.physics=='musa' else None,
               'state_device':str(env.qpos.device),'reference_actor_device':str(next(env.actor.parameters()).device) if env.actor else None}
    (out/'ownership.json').write_text(json.dumps(ownership,indent=2))
    cpu_steps=0;cpu_substeps=0;original=mujoco.mj_step
    def audit(*args,**kwargs):
        nonlocal cpu_steps,cpu_substeps
        cpu_steps+=1;cpu_substeps+=int(kwargs.get('nstep',1));return original(*args,**kwargs)
    mujoco.mj_step=audit
    if a.check:
        for _ in range(32):env.step(np.zeros((env.num_envs,env.action_count),np.float32))
        assert torch.isfinite(env.qpos).all()
        clocks=env.simulation_times();np.testing.assert_allclose(clocks,.64,rtol=0,atol=1e-4)
        (out/'result.json').write_text(json.dumps({'check_passed':True,**ownership,'cpu_mj_step_calls':cpu_steps,
                                                  'physical_time_range_seconds':[float(clocks.min()),float(clocks.max())]},indent=2))
        print('G1 walking environment check passed',a.physics,ownership,flush=True);env.close();return
    resume_sha=None;resume_loaded_hash=None
    if a.resume:
        checkpoint=ROOT/a.resume;previous=json.loads((checkpoint.parent/'arguments.json').read_text())
        parent_recipe=previous.get('recipe','legacy')
        compatible=parent_recipe==a.recipe or {parent_recipe,a.recipe}<=set(['legged12-v1','legged12-v2','legged12-v3','legged12-v4'])
        assert previous['mode']==a.mode and compatible
        resume_sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        model=PPO.load(checkpoint,env=env,device='musa',tensorboard_log=str(out/'tensorboard'))
        resume_loaded_hash=digest(model.policy)
        model.set_random_seed(a.seed)
        model.n_envs=env.num_envs;model.n_steps=a.rollout_steps;model.batch_size=a.batch_size;model.n_epochs=a.epochs;model.ent_coef=a.entropy_coef
        model.rollout_buffer=model.rollout_buffer_class(model.n_steps,model.observation_space,model.action_space,
                            device=model.device,gamma=model.gamma,gae_lambda=model.gae_lambda,n_envs=env.num_envs,**model.rollout_buffer_kwargs)
        if a.optimizer!='auto':
            for group in model.policy.optimizer.param_groups:group['foreach']=a.optimizer=='foreach'
        if a.reset_log_std is not None:
            with torch.no_grad():model.policy.log_std.fill_(a.reset_log_std)
    else:
        opt_kwargs={'eps':1e-5}
        if a.optimizer!='auto':opt_kwargs['foreach']=a.optimizer=='foreach'
        model=PPO('MlpPolicy',env,device='musa',n_steps=a.rollout_steps,batch_size=a.batch_size,n_epochs=a.epochs,seed=a.seed,
                  learning_rate=a.learning_rate or (1e-4 if not is_scratch else 3e-4),ent_coef=a.entropy_coef,target_kl=.02 if a.recipe.startswith('legged12-') else .01,
                  policy_kwargs={'net_arch':dict(pi=[128,128],vf=[128,128]),'log_std_init':-2 if not is_scratch else -1,'optimizer_kwargs':opt_kwargs},
                  tensorboard_log=str(out/'tensorboard'),verbose=0)
    if a.learning_rate is not None:
        from stable_baselines3.common.utils import FloatSchedule
        model.learning_rate=a.learning_rate;model.lr_schedule=FloatSchedule(a.learning_rate)
    assert all(p.device.type=='musa' for p in model.policy.parameters())
    assert (env.num_envs*model.n_steps)%model.batch_size==0
    (out/'algorithm.json').write_text(json.dumps({'rollout_steps':model.n_steps,'batch_size':model.batch_size,'epochs':model.n_epochs,
                                                'optimizer':type(model.policy.optimizer).__module__+'.'+type(model.policy.optimizer).__name__,
                                                'foreach':model.policy.optimizer.param_groups[0].get('foreach'),
                                                'adam_eps':model.policy.optimizer.param_groups[0]['eps'],'entropy_coef':model.ent_coef},indent=2))
    if is_scratch:assert env.actor is None
    evalenv=Env(worlds=10,speed=a.speed,residual_scale=env.scale,scratch=is_scratch,recipe=a.recipe)
    before_hash=digest(model.policy);reference_hash=digest(env.actor) if env.actor else None
    before=evaluate(model,evalenv,out,'before')
    if not a.defer_render:render_trajectory(evalenv,out,'before')
    env.seed(a.seed);env.clear_profile();start_step=model.num_timesteps;start=time.perf_counter()
    model.learn(a.steps,callback=Metrics(out),reset_num_timesteps=not bool(a.resume))
    torch.musa.synchronize()
    if a.physics=='musa':ax.synchronize()
    elapsed=time.perf_counter()-start
    after_hash=digest(model.policy);model.save(out/'policy')
    trained=evaluate(model,evalenv,out,'after')
    kind=('Continued PPO from this project random-init lineage' if a.resume else 'PPO from random weights') if is_scratch else 'PPO residual fine-tuning of a frozen official actor'
    result={'mode':a.mode,'pretrained_weights':not is_scratch,'training_type':kind,
            'timesteps':model.num_timesteps,'training_transitions_this_run':model.num_timesteps-start_step,
            'worlds':a.worlds,'seed':a.seed,'wall_seconds_training':elapsed,'recipe':a.recipe,
            'resumed_own_checkpoint':a.resume,'resume_checkpoint_file_sha256':resume_sha,
            'resume_loaded_state_sha256':resume_loaded_hash,'exploration_log_std_reset':a.reset_log_std,
            'parent_recipe':previous.get('recipe','legacy') if a.resume else None,
            'control_dt':.02,'physics_timestep':env.model.opt.timestep,
            'physics':'native MUSA MuJoCo; direct dispatch' if a.physics=='musa' else 'CPU MuJoCo persistent threaded rollout; PPO on MUSA',
            'state_device':str(env.qpos.device),'policy_devices':sorted({str(p.device) for p in model.policy.parameters()}),
            'gradient_devices':sorted({str(p.grad.device) for p in model.policy.parameters() if p.grad is not None}),
            'cpu_mj_step_calls':cpu_steps,'cpu_integration_substeps':cpu_substeps,'before_sha256':before_hash,'after_sha256':after_hash,
            'gravity':env.model.opt.gravity.tolist(),'root_joint_type':int(env.model.jnt_type[0]),
            'pretrained_actor_loaded':env.actor is not None,
            'parameters_changed':before_hash!=after_hash,'reference_actor_sha256':reference_hash,
            'reference_actor_unchanged':reference_hash==digest(env.actor) if env.actor else None,'optimization_epochs':model._n_updates,
            'adam_step_counters':sorted({int(s['step'].item()) for s in model.policy.optimizer.state.values()}),
            'baseline_evaluation':before,'trained_evaluation':trained,
            'walking_10s_episodes_passed':sum(row['walking_10s_passed'] for row in trained),
            'evaluation_episodes':len(trained),'environment_wall_profile':env.profile,**ownership}
    (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
    assert result['parameters_changed'] and ((cpu_steps==0) if a.physics=='musa' else (cpu_steps>0))
    if not a.defer_render:
        render_trajectory(evalenv,out,'after')
        (out/'render-complete.txt').write_text('CPU Mesa rendered recorded '+a.physics+' physics trajectories; no integration replay.\n')
    else:(out/'render-deferred.txt').write_text('Raw evaluation trajectories retained; no video rendered by this run.\n')
    from g1_walking_dashboard import build
    build(out)
    evalenv.close();env.close()

if __name__=='__main__':main()
```

</details>

## scripts/g1_reference_check.py

SHA256：`b39614618533ab84ddddfd2fd5b5c8ef525bd715e802e051a894662fa520e1fb`

<details>
<summary>展开完整源码</summary>

```python
"""Official walking policy parity/transfer check. This is inference, not training."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
import imageio.v2 as imageio
import mujoco
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]


def load_reference_model():
    directory=ROOT/'reference/playground-g1'
    assets={p.name:p.read_bytes() for p in directory.glob('*.xml')}
    assets.update({p.name:p.read_bytes() for p in (ROOT/'reference/sources/menagerie/unitree_g1/assets').iterdir() if p.is_file()})
    # The official asset loader also keys meshes by basename. Strip the original
    # checkout-relative mesh prefix, retaining identical mesh bytes/geometry.
    xml=assets['g1_mjx_feetonly.xml'].decode()
    prefix='../../../../../mujoco_menagerie/unitree_g1/assets/'
    assets['g1_mjx_feetonly.xml']=xml.replace(prefix,'').encode()
    m=mujoco.MjModel.from_xml_string(assets['scene_mjx_feetonly_flat_terrain.xml'].decode(),assets=assets)
    d=mujoco.MjData(m);mujoco.mj_resetDataKeyframe(m,d,1);mujoco.mj_forward(m,d)
    d.qacc_warmstart[:]=d.qacc
    return m,d


class ReferenceActor(torch.nn.Module):
    """Exact Torch implementation of this locked official ONNX actor."""
    def __init__(self):
        super().__init__()
        import onnx
        from onnx import numpy_helper
        path=ROOT/'reference/playground-g1/g1_policy.onnx'
        graph=onnx.load(path).graph
        expected=['Sub','Mul','Gemm','Sigmoid','Mul','Gemm','Sigmoid','Mul','Gemm','Sigmoid','Mul','Gemm','Split','Tanh']
        assert [n.op_type for n in graph.node]==expected
        values={v.name:numpy_helper.to_array(v).copy() for v in graph.initializer}
        self.register_buffer('mean',torch.from_numpy(values[graph.node[0].input[1]]))
        self.register_buffer('invstd',torch.from_numpy(values[graph.node[1].input[1]]))
        self.layers=torch.nn.ModuleList()
        for node in graph.node:
            if node.op_type!='Gemm':continue
            attrs={a.name:onnx.helper.get_attribute_value(a) for a in node.attribute}
            assert attrs.get('transA',0)==0 and attrs.get('transB',0)==0
            assert attrs.get('alpha',1)==1 and attrs.get('beta',1)==1
            w=values[node.input[1]];b=values[node.input[2]]
            layer=torch.nn.Linear(w.shape[0],w.shape[1])
            with torch.no_grad():layer.weight.copy_(torch.from_numpy(w.T.copy()));layer.bias.copy_(torch.from_numpy(b))
            self.layers.append(layer)
        self.eval().requires_grad_(False)

    def forward(self,obs):
        x=(obs-self.mean)*self.invstd
        for layer in self.layers[:-1]:x=torch.nn.functional.silu(layer(x))
        return torch.tanh(self.layers[-1](x)[...,:29])


def reference_obs(m,d,last,phase,command):
    rotation=d.site_xmat[m.site('imu_in_pelvis').id].reshape(3,3)
    return np.concatenate([d.sensor('local_linvel_pelvis').data,d.sensor('gyro_pelvis').data,
                           rotation.T@np.array([0,0,-1]),command,
                           d.qpos[7:]-m.keyframe('knees_bent').qpos[7:],d.qvel[6:],last,
                           np.cos(phase),np.sin(phase)]).astype(np.float32)


def main():
    import onnxruntime as ort
    p=argparse.ArgumentParser();p.add_argument('--backend',choices=['cpu','musa'],required=True)
    p.add_argument('--seconds',type=float,default=10);p.add_argument('--speed',type=float,default=.4)
    p.add_argument('--out',required=True);p.add_argument('--video',action='store_true')
    a=p.parse_args();out=ROOT/a.out;out.mkdir(parents=True,exist_ok=False)
    (out/'code').mkdir();shutil.copy2(__file__,out/'code'/Path(__file__).name)
    (out/'arguments.json').write_text(json.dumps(vars(a),indent=2))
    shutil.copy2(ROOT/'reference/playground-g1/reference.lock.json',out/'upstream.lock.json')
    torch.set_num_threads(1);m,cpu=load_reference_model();dt=.02;substeps=round(dt/m.opt.timestep)
    actor=ReferenceActor();options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
    session=ort.InferenceSession(str(ROOT/'reference/playground-g1/g1_policy.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
    rng=np.random.default_rng(42);samples=rng.normal(size=(1,103)).astype(np.float32)
    expected=session.run(None,{'obs':samples})[0]
    parity={'torch_cpu_max_abs_error':float(np.max(np.abs(actor(torch.from_numpy(samples)).detach().numpy()-expected)))}
    assert parity['torch_cpu_max_abs_error']<1e-5
    ax=mjw=native=None
    if a.backend=='musa':
        import torch_musa
        import axinfra as ax
        import mujoco_warp.musa_api as mjw
        torch.zeros(1,device='musa');mjw.init();actor=actor.to('musa')
        actual=actor(torch.from_numpy(samples).to('musa')).cpu().numpy()
        parity['torch_musa_max_abs_error']=float(np.max(np.abs(actual-expected)))
        assert parity['torch_musa_max_abs_error']<1e-4
        with ax.ScopedDevice('musa:0'):
            model=mjw.put_model(m);native=mjw.put_data(m,cpu,nworld=1,nconmax=128,njmax=512)
    phase=np.array([0.,np.pi]);last=np.zeros(29,np.float32);poses=[];rows=[];cmd=np.array([a.speed,0,0]);start=time.perf_counter()
    renderer=writer=camera=None
    if a.video:
        m.vis.global_.offwidth=960;m.vis.global_.offheight=540;m.vis.quality.shadowsize=1024
        renderer=mujoco.Renderer(m,height=540,width=960);camera=mujoco.MjvCamera()
        camera.distance=3.2;camera.azimuth=125;camera.elevation=-16
        writer=imageio.get_writer(out/'reference.mp4',fps=25,codec='libx264',macro_block_size=2)
    for i in range(round(a.seconds/dt)):
        obs=reference_obs(m,cpu,last,phase,cmd)
        with torch.no_grad():action=actor(torch.from_numpy(obs[None]).to('musa' if native is not None else 'cpu')).cpu().numpy()[0]
        ctrl=m.keyframe('knees_bent').qpos[7:]+.5*action
        cpu.ctrl[:]=ctrl
        if native is None:
            for _ in range(substeps):mujoco.mj_step(m,cpu)
        else:
            with ax.ScopedDevice('musa:0'):
                native.ctrl.assign(np.asarray(ctrl[None],np.float32))
                for _ in range(substeps):mjw.step(model,native)
                ax.synchronize();cpu.qpos[:]=native.qpos.numpy()[0];cpu.qvel[:]=native.qvel.numpy()[0]
            mujoco.mj_forward(m,cpu) # observation/render preparation, no CPU integration
        last=action;phase=(phase+2*np.pi*1.5*dt+np.pi)%(2*np.pi)-np.pi
        q=cpu.qpos.copy();poses.append(q);up=float(1-2*(q[4]**2+q[5]**2))
        healthy=bool(np.isfinite(q).all() and .45<q[2]<1.3 and up>.7)
        rows.append({'seconds':(i+1)*dt,'x':float(q[0]),'y':float(q[1]),'height':float(q[2]),'upright':up,'healthy':healthy})
        if (i+1)%50==0:print(json.dumps(rows[-1]),flush=True)
        if writer and i%2==0:
            camera.lookat[:]=[q[0],q[1],.7];renderer.update_scene(cpu,camera=camera);writer.append_data(renderer.render())
        if not healthy:break
    if writer:writer.close();renderer.close()
    np.savez_compressed(out/'trajectory.npz',qpos=poses)
    result={'experiment':'official pretrained policy transfer check; no training','pretrained_weights':True,
            'backend':a.backend,'policy_device':str(next(actor.parameters()).device),'requested_seconds':a.seconds,
            'completed_seconds':rows[-1]['seconds'],'forward_distance_m':rows[-1]['x']-rows[0]['x'],
            'terminated':not rows[-1]['healthy'],'wall_seconds':time.perf_counter()-start,'parity':parity,
            'physics_timestep':m.opt.timestep,'control_dt':dt,'command_m_s':a.speed,'samples':rows,
            'cpu_mj_step_calls':len(rows)*substeps if native is None else 0,
            'upstream_lock_sha256':hashlib.sha256((ROOT/'reference/playground-g1/reference.lock.json').read_bytes()).hexdigest()}
    (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='samples'}),flush=True)

if __name__=='__main__':main()
```

</details>

## scripts/g1_scratch_recipe.py

SHA256：`734db7ba1c55e3cbaf824eb0f6c44f1b136feceaf2ac3477c7b4e223b807f83b`

<details>
<summary>展开完整源码</summary>

```python
"""Explicit, untrained locomotion task settings shared by CPU and MUSA physics."""
import numpy as np
from pathlib import Path

LEG_RULES={
    'id':'legged12-v1','source_model':'locked Menagerie unitree_g1/scene_mjx.xml',
    'actions':12,'observations':50,'action_scale_rad':.5,'control_dt':.02,
    'leg_kp':[100,100,100,150,40,40]*2,'leg_kd':[2,2,2,4,2,2]*2,
    'kd_location':'actuator velocity bias; passive leg damping zero',
    'reward_scale':.02,'tracking_sigma':.25,'termination_cost':100,
    'foot_swing_height':.10,'phase_hz':1.5,'pretrained_actor':False,
}

def recipe_rules(recipe):
    rule={**LEG_RULES,'id':recipe}
    if recipe=='legged12-v2':
        rule.update(foot_swing_height=.06,tracking_sigma=.06,foot_phase_weight=2.,foot_phase_sigma=.0016,
                    low_foot_slip_weight=3.,low_foot_height=.015,yaw_reward_zero_centered=True)
    if recipe in ('legged12-v3','legged12-v4'):
        rule.update(foot_swing_height=.06,tracking_sigma=.16,phase_hz=1.,
                    foot_phase_form='linear swing clearance plus stance height',foot_phase_weight=2.,
                    low_foot_slip_weight=.5,low_foot_height=.01,feet_air_time_weight=4.,
                    air_time_threshold=.1,air_time_cap=.4)
    if recipe=='legged12-v4':
        rule.update(foot_swing_height=.05,phase_hz=.8,foot_phase_weight=10.,
                    pelvis_lateral_target_amplitude=.07,pelvis_lateral_weight=5.,
                    pelvis_lateral_sigma=.0036)
    return rule

def load_task_model(recipe):
    if recipe=='legacy':
        from g1_reference_check import load_reference_model
        return load_reference_model()
    if recipe not in ('legged12-v1','legged12-v2','legged12-v3','legged12-v4'):raise ValueError(recipe)
    import mujoco
    path=Path(__file__).resolve().parents[1]/'reference/sources/menagerie/unitree_g1/scene_mjx.xml'
    model=mujoco.MjModel.from_xml_path(str(path));data=mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model,data,0)
    assert (model.nq,model.nv,model.nu)==(36,35,29)
    assert all(model.jnt_dofadr[model.actuator_trnid[i,0]]==6+i for i in range(12))
    kp=np.asarray(LEG_RULES['leg_kp']);kd=np.asarray(LEG_RULES['leg_kd'])
    model.actuator_gainprm[:12,0]=kp;model.actuator_biasprm[:12,1]=-kp;model.actuator_biasprm[:12,2]=-kd
    for i in range(12):model.dof_damping[model.jnt_dofadr[model.actuator_trnid[i,0]]]=0
    mujoco.mj_forward(model,data);data.qacc_warmstart[:]=data.qacc
    return model,data

def select_observation(raw,xp):
    pieces=[raw[:,:12],raw[:,12:24],raw[:,41:53],raw[:,70:82],raw[:,[99,101]]]
    return xp.concatenate(pieces,axis=1) if xp is np else xp.cat(pieces,dim=1)

def task_reward(qpos,qvel,velocity,gyro,foot_positions,phase,home,speed,healthy,xp,variant='legged12-v1',foot_velocity=None,landing_air_time=None):
    up=1-2*(qpos[:,4]*qpos[:,4]+qpos[:,5]*qpos[:,5])
    error_x=velocity[:,0]-speed
    swing=xp.sin(phase)
    swing=xp.maximum(swing,0) if xp is np else xp.clamp(swing,min=0)
    rule=recipe_rules(variant)
    desired=rule['foot_swing_height']*swing
    foot_error=foot_positions[:,:,2]-desired
    delta=qpos[:,7:19]-home[7:19]
    hip_delta=qpos[:,[8,9,14,15]]-home[[8,9,14,15]]
    reward=(xp.exp(-(error_x*error_x+velocity[:,1]*velocity[:,1])/rule['tracking_sigma'])
            +.75*(xp.exp(-gyro[:,2]*gyro[:,2]/.25)-(1 if variant=='legged12-v2' else 0))
            -.15*(gyro[:,:2]*gyro[:,:2]).sum(1)-2*(1-up)
            +rule.get('foot_phase_weight',1.)*xp.exp(-(foot_error*foot_error).sum(1)/rule.get('foot_phase_sigma',.01))
            -.1*(delta*delta).sum(1)-.25*xp.abs(hip_delta).sum(1)
            -.001*(qvel[:,6:18]*qvel[:,6:18]).sum(1)-100*(~healthy))
    if variant in ('legged12-v3','legged12-v4'):
        z=foot_positions[:,:,2]
        clearance=xp.clip(z/rule['foot_swing_height'],0,1) if xp is np else xp.clamp(z/rule['foot_swing_height'],min=0,max=1)
        swing_mask=xp.sin(phase)>0
        phase_score=(clearance*swing_mask+xp.exp(-z*z/.0001)*(~swing_mask)).sum(1)
        reward-=rule['foot_phase_weight']*xp.exp(-(foot_error*foot_error).sum(1)/rule.get('foot_phase_sigma',.01))
        reward+=rule['foot_phase_weight']*phase_score
        assert landing_air_time is not None
        reward+=rule['feet_air_time_weight']*landing_air_time.sum(1)
        if variant=='legged12-v4':
            lateral_target=foot_positions[:,:,1].mean(1)-rule['pelvis_lateral_target_amplitude']*xp.sin(phase[:,0])
            reward+=rule['pelvis_lateral_weight']*xp.exp(-(qpos[:,1]-lateral_target)**2/rule['pelvis_lateral_sigma'])
    if variant in ('legged12-v2','legged12-v3','legged12-v4'):
        assert foot_velocity is not None
        low=foot_positions[:,:,2]<rule['low_foot_height']
        slip=(foot_velocity[:,:,:2]*foot_velocity[:,:,:2]).sum(2)
        reward-=rule['low_foot_slip_weight']*(slip*low).sum(1)
    return .02*reward
```

</details>

## scripts/g1_scratch_report.py

SHA256：`eff2d53b6ef3d5c827da93293b4bb17c081e262b4331ee4ae444d060c37b4ee6`

<details>
<summary>展开完整源码</summary>

```python
"""Plot verified scratch learning history and independently integrated states."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--training',required=True);p.add_argument('--evaluation',required=True)
    p.add_argument('--out',required=True);a=p.parse_args()
    training=ROOT/a.training;evaluation=ROOT/a.evaluation;out=ROOT/a.out;out.mkdir(parents=True,exist_ok=True)
    proof=json.loads((evaluation/'independent-verification.json').read_text())
    assert proof['from_random_weights_walking_achieved'] and proof['episodes_passed']==10
    lineage=json.loads((training/'scratch-lineage-verification.json').read_text())
    trace=np.load(evaluation/'reloaded-all-trajectories.npz');q=trace['qpos'];feet=trace['foot_positions']
    time=(np.arange(len(q))+1)*float(trace['control_dt'])
    plt.style.use('dark_background');fig,axes=plt.subplots(2,2,figsize=(12,8),dpi=160)
    colors=['#67edb7','#e8c176','#87bfff','#ec9eae','#bdb1ed']
    table=[];metrics_csv=[]
    for i,stage in enumerate(lineage['root_to_final']):
        run=ROOT/stage['run'];args=json.loads((run/'arguments.json').read_text());result=json.loads((run/'result.json').read_text())
        rows=[json.loads(x) for x in (run/'metrics.jsonl').read_text().splitlines()]
        observed=[r for r in rows if r['mean_episode_length'] is not None]
        axes[0,0].plot([r['steps']/1e6 for r in observed],[r['mean_episode_length'] for r in observed],
                       label=f"Stage {i+1}: {args['physics']} physics",color=colors[i%len(colors)],lw=1.4)
        table.append({'run':stage['run'],'recipe':args['recipe'],'seed':args['seed'],'physics':args['physics'],
                      'transitions':result['training_transitions_this_run'],'learning_wall_seconds':result['wall_seconds_training'],
                      'cumulative_transitions':result['timesteps'],'adam_cumulative_steps':result['adam_step_counters']})
        for r in rows:metrics_csv.append([stage['run'],r['steps'],r['mean_episode_length'],r['mean_episode_return']])
    axes[0,0].set(title='Actual PPO rollout lengths, with each curriculum stage',xlabel='Cumulative transitions (millions)',ylabel='Mean episode steps',ylim=(0,510))
    axes[0,0].axhline(500,color='#acbbc8',ls='--',lw=.7);axes[0,0].legend(fontsize=7)
    for i in range(10):axes[0,1].plot(time,q[:,i,0],lw=1,alpha=.65,color=colors[i%len(colors)])
    axes[0,1].set(title='New native MUSA process: 10 forward trajectories',ylabel='Forward position (m)')
    for side,color,label in [(0,colors[0],'Left foot'),(1,colors[1],'Right foot')]:
        axes[1,0].plot(time,feet[:,0,side,2],color=color,label=label,lw=1)
    axes[1,0].set(title='Recorded foot lifts: one complete episode',ylabel='Foot site height (m)');axes[1,0].legend(fontsize=8)
    axes[1,1].fill_between(time,q[:,:,2].min(1),q[:,:,2].max(1),color=colors[0],alpha=.7,label='Range across all 10 episodes')
    axes[1,1].axhline(.45,color=colors[1],ls='--',label='Fall threshold')
    axes[1,1].set(title='Root height from independent native evaluation',ylabel='Root height (m)',ylim=(.4,max(.85,float(q[:,:,2].max())+.02)))
    axes[1,1].legend(fontsize=8)
    for ax in [axes[0,1],axes[1,0],axes[1,1]]:ax.set_xlabel('Simulated seconds')
    for ax in axes.flat:ax.grid(alpha=.18)
    fig.suptitle('GPUFree | MTT S4000 | G1 learned from random weights',fontsize=15)
    fig.text(.5,.012,'No pretrained actor. CPU/GPU physics stages are identified separately; all policy updates run on MUSA.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.035,1,.95))
    fig.savefig(out/'g1-from-scratch-validation.png');fig.savefig(out/'g1-from-scratch-validation.svg');plt.close(fig)
    svg=out/'g1-from-scratch-validation.svg';svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    with (out/'g1-from-scratch-rollout-metrics.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['run','cumulative_transitions','mean_episode_steps','mean_episode_return']);writer.writerows(metrics_csv)
    (out/'g1-from-scratch-summary.json').write_text(json.dumps({'stages':table,'independent_acceptance':proof},indent=2))
    print(json.dumps(table,indent=2))

if __name__=='__main__':main()
```

</details>

## scripts/g1_walking_dashboard.py

SHA256：`69e783e16b19b39e5af8dc0b9e9244227abc538cb33a1ec951c61391b9995bb5`

<details>
<summary>展开完整源码</summary>

```python
"""Build a GPUFree browser view from actual walking training/evaluation files."""
import argparse
import base64
import html
import json
from pathlib import Path
from urllib.parse import quote
import os
import tempfile

ROOT=Path(__file__).resolve().parents[1]

def build(run=None,reference=False,evaluation_run=None,initial_run=None):
    if reference and run is None:run=ROOT/'artifacts/g1-walking-finetune-seed123-r1'
    if run is None:
        paths=sorted(ROOT.glob('artifacts/g1-walking-*/arguments.json'),key=lambda p:p.stat().st_mtime)
        if not paths:return
        run=paths[-1].parent
    else:run=ROOT/run
    def read(name,default):
        try:return json.loads((run/name).read_text())
        except (OSError,ValueError):return default
    result=read('result.json',{});arguments=read('arguments.json',{})
    assessment=ROOT/evaluation_run if evaluation_run else run
    initial=ROOT/initial_run if initial_run else run
    if evaluation_run:
        assessed=json.loads((assessment/'result.json').read_text())
        assert assessed['saved_policy_state_sha256']==result['after_sha256']
        evaluation=json.loads((assessment/'reloaded-evaluation.json').read_text())
    else:evaluation=read('after-evaluation.json',[])
    rows=[]
    lineage=read('scratch-lineage-verification.json',{})
    training_runs=[ROOT/s['run'] for s in lineage.get('root_to_final',[])] or [run]
    for stage in training_runs:
      if (stage/'metrics.jsonl').exists():
        for line in (stage/'metrics.jsonl').read_text().splitlines():
            try:rows.append(json.loads(line))
            except ValueError:pass
    last=rows[-1] if rows else {}
    observed=[row for row in rows if row.get('mean_episode_length') is not None]
    points=' '.join(f'{40+row["steps"]/max(1,last.get("steps",1))*840:.1f},{220-row["mean_episode_length"]/500*190:.1f}' for row in observed)
    def video(label,directory):
        file=directory/f'{label}.mp4'
        if not file.exists():return '<p>评估轨迹渲染完成后显示视频。</p>'
        return '<video controls muted playsinline preload="metadata" src="data:video/mp4;base64,'+base64.b64encode(file.read_bytes()).decode()+'"></video>'
    cells=''.join(f'<tr><td>{r["environment"]}</td><td>{r["seconds"]:.2f}</td><td>{r["forward_distance_m"]:.2f}</td><td>{r["foot_alternations"]}</td><td>{"通过" if r["walking_10s_passed"] else "未通过"}</td></tr>' for r in evaluation)
    public=os.getenv('GPUFREE_BROWSER_PATH')
    if not public and ROOT.is_relative_to(Path('/root')):public=str(ROOT.relative_to('/root'))
    completed='训练与评估已完成' if result else '正在运行 · 15 秒更新'
    scratch=arguments.get('mode')=='scratch'
    notebook_file='G1_From_Scratch.ipynb' if scratch else 'G1_Walking.ipynb'
    notebook='/lab/tree/'+quote(public+'/'+notebook_file,safe='/') if public else '../'+notebook_file
    article='from-scratch.html' if scratch else 'g1-walking-10s.html'
    cpu_physics=arguments.get('physics','musa')=='cpu'
    mode='PPO 残差微调 · 官方预训练基策略冻结' if not scratch else '随机初始化 PPO · 未加载官方 actor'
    note='微调结果不计入从随机权重学会步态的最终验收。' if not scratch else '从随机权重开始，按本轮独立评估判断是否学会步态。'
    before_label='训练前 · 随机权重' if scratch else '微调前'
    if scratch and arguments.get('resume'):before_label='本轮训练前 · 自有检查点'
    after_label='训练后 · 本次策略' if scratch else '本次微调后'
    if initial_run:before_label='最初随机策略 · CPU 物理'
    if evaluation_run:after_label='保存权重重载 · 原生 MUSA 独立复测'
    gpu_work='原生物理、12 个腿部动作的策略网络与反向传播；其他关节保持固定目标。' if scratch else '原生物理、官方基策略推理与残差策略训练。'
    physics_card='CPU / MUSA / MUSA' if cpu_physics else 'MUSA / MUSA / MUSA'
    render_note='CPU MuJoCo 采样轨迹由 CPU Mesa 渲染。' if cpu_physics else 'GPU 物理轨迹由 CPU Mesa 渲染；视频不新增动力学积分。'
    if cpu_physics:gpu_work='策略网络推理与反向传播。CPU 承担 MuJoCo 物理采样，原生 MUSA 验收需单独运行。'
    if evaluation_run:render_note='右侧为独立原生 MUSA 物理的实际轨迹，CPU Mesa 仅负责成像。前置 CPU 物理课程与本轮原生 MUSA 训练分别留存，全部策略更新均在 S4000 / MUSA。'
    text=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="15"><title>GPUFree · G1 十秒行走实验</title><style>
body{{margin:0;background:#08141e;color:#ecf7f5;font:16px/1.7 system-ui,sans-serif}}main{{max-width:1120px;margin:auto;padding:28px}}.brand{{font-size:34px;font-weight:850;color:#67edb7}}h1{{font-size:38px;margin:20px 0}}h2{{font-size:24px}}p{{color:#adc7d0}}section{{background:#102530;padding:24px;margin:22px 0;border:1px solid #28424b;border-radius:12px}}.stats{{display:flex;gap:35px;flex-wrap:wrap}}strong{{color:#67edb7;font-size:28px}}a{{color:#78dcc6}}.videos{{display:grid;grid-template-columns:1fr 1fr;gap:20px}}video{{width:100%;background:#02080b}}svg{{width:100%;max-height:260px}}table{{width:100%;border-collapse:collapse}}td,th{{border-bottom:1px solid #34515d;text-align:left;padding:8px}}.notice{{border-left:3px solid #e8c176;padding-left:15px;color:#e8d7b5}}@media(max-width:700px){{.videos{{grid-template-columns:1fr}}h1{{font-size:29px}}main{{padding:16px}}}}</style><main>
<div class="brand">GPUFree <span style="font-size:15px;color:#a8c5ce">算力自由 · ROBOTICS LAB</span></div>
<h1>G1 × MTT S4000：连续十秒行走实验</h1><p>{html.escape(completed)} · {html.escape(run.name)}</p>
<p class="notice">{html.escape(mode)}。{note}训练前后分别独立评估，完整代码、权重与轨迹均保留。</p>
<p><a target="_blank" href="{html.escape(notebook)}">打开 GPUFree 行走训练笔记本</a> · <a href="../docs/{article}">技术记录</a> · <a href="{'walking.html' if reference else 'walking-reference.html'}">{'本轮实时训练' if reference else '已验收十秒微调'}</a></p>
<section class="stats"><div>真实训练采样<br><strong>{result.get('timesteps',last.get('steps',0)):,}</strong></div><div>{'原生 MUSA 独立验收' if evaluation_run else ('CPU 训练内评估' if cpu_physics else '十秒行走评估通过')}<br><strong>{sum(r['walking_10s_passed'] for r in evaluation)} / {len(evaluation) if evaluation else '待评估'}</strong></div><div>本轮物理 / 策略 / 梯度<br><strong>{physics_card}</strong></div></section>
<section><h2>真实训练曲线</h2><p>纵轴：最近回合平均步数，500 步为 10 秒；横轴：训练采样。尚无完整回合的批次不画为零。</p><svg viewBox="0 0 920 250"><path d="M40 25V220H900" stroke="#7499a7" fill="none"/><polyline points="{points}" stroke="#67edb7" stroke-width="3" fill="none"/><text x="3" y="28" fill="#a8c5ce">500</text><text x="40" y="245" fill="#a8c5ce">0</text><text x="750" y="245" fill="#a8c5ce">{last.get('steps',0):,}</text></svg></section>
<section><h2>真实评估轨迹 · 25 fps / 1 倍速</h2><div class="videos"><div><h3>{before_label}</h3>{video('before',initial)}</div><div><h3>{after_label}</h3>{video('reloaded' if evaluation_run else 'after',assessment)}</div></div><p>{render_note}</p></section>
<section><h2>逐回合验收</h2><p>10 秒未跌倒、前进至少 1 米、双脚至少 6 次交替抬升。仅验证固定平面和指定命令范围。</p><table><tr><th>环境</th><th>秒</th><th>前进 / 米</th><th>双脚交替</th><th>结果</th></tr>{cells}</table></section>
<p>CPU：调度、NumPy 接口、视频渲染。MUSA：{gpu_work}上游后端仍有已记录的碰撞测试失败，镜像冷启动尚未验收。</p></main></html>'''
    if reference or evaluation_run or (run/'render-complete.txt').exists():text=text.replace('<meta http-equiv="refresh" content="15">','')
    dest=ROOT/('web/walking-reference.html' if reference else 'web/walking.html');dest.parent.mkdir(parents=True,exist_ok=True)
    for target in (dest,ROOT/'web'/f'{run.name}.html'):
        with tempfile.NamedTemporaryFile(mode='w',dir=target.parent,prefix=target.name+'.',suffix='.tmp',delete=False) as f:
            f.write(text);temporary=Path(f.name)
        temporary.replace(target)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run');p.add_argument('--reference',action='store_true')
    p.add_argument('--evaluation');p.add_argument('--initial');args=p.parse_args()
    build(args.run,args.reference,args.evaluation,args.initial)
```

</details>

## scripts/g1_walking_report.py

SHA256：`679c54a3d3b1eaeb90c0ffd479a628866acdb51ebfeb502162f34b89602603ec`

<details>
<summary>展开完整源码</summary>

```python
"""Plot the recorded states and actual rollout metrics for the article."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--training',required=True);p.add_argument('--out',default='artifacts/figures');a=p.parse_args()
run=ROOT/a.run;training=ROOT/a.training;out=ROOT/a.out;out.mkdir(parents=True,exist_ok=True)
trace=np.load(run/'reloaded-all-trajectories.npz');q=trace['qpos'];feet=trace['foot_positions'];t=(np.arange(len(q))+1)*float(trace['control_dt'])
metrics=[json.loads(line) for line in (training/'metrics.jsonl').read_text().splitlines()]
with (out/'g1-walking-rollout-metrics.csv').open('w',newline='') as f:
    writer=csv.writer(f);writer.writerow(['steps','mean_episode_length','mean_episode_return'])
    for row in metrics:writer.writerow([row['steps'],row['mean_episode_length'],row['mean_episode_return']])
plt.style.use('dark_background');fig,axes=plt.subplots(2,2,figsize=(12,8),dpi=160)
for i in range(q.shape[1]):axes[0,0].plot(t,q[:,i,0],alpha=.65,lw=1.2)
axes[0,0].set(title='Reloaded policy: 10 recorded forward trajectories',ylabel='Forward position (m)')
axes[0,1].fill_between(t,q[:,:,2].min(axis=1),q[:,:,2].max(axis=1),color='#67edb7',alpha=.7,label='Range across 10 episodes')
axes[0,1].axhline(.45,color='#edc578',ls='--',label='Fall threshold');axes[0,1].set(title='Root height remains above threshold',ylabel='Height (m)',ylim=(.4,.85));axes[0,1].legend(fontsize=8)
for side,color,name in [(0,'#67edb7','Left foot'),(1,'#edc578','Right foot')]:axes[1,0].plot(t,feet[:,0,side,2],color=color,label=name,lw=1)
axes[1,0].set(title='One episode: alternating foot lifts',ylabel='Foot site height (m)');axes[1,0].legend(fontsize=8)
observed=[r for r in metrics if r['mean_episode_return'] is not None]
axes[1,1].plot([r['steps'] for r in observed],[r['mean_episode_return'] for r in observed],marker='o',color='#67edb7')
axes[1,1].set(title='Actual PPO training rollout returns',ylabel='Mean episode return',xlabel='Training transitions',ylim=(0,1600),xlim=(0,max(r['steps'] for r in metrics)))
for ax in axes.flat:ax.grid(alpha=.18)
for ax in [axes[0,0],axes[0,1],axes[1,0]]:ax.set_xlabel('Simulated seconds')
fig.suptitle('GPUFree | MTT S4000 | G1 native MUSA physics + PPO residual fine-tuning',fontsize=14)
fig.text(.5,.01,'Frozen official base actor already walked before fine-tuning. These results do not establish learning a gait from scratch.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.03,1,.95));fig.savefig(out/'g1-walking-validation.png');plt.close(fig)
print('Exported recorded-state figure and raw training CSV')
```

</details>

## scripts/make_demo.py

SHA256：`49349e32a571fc60a563a24667ad2e67e39a520dc08125689e801fb007ac1f28`

<details>
<summary>展开完整源码</summary>

```python
"""GPUFree-branded video made only from recorded experiment frames and metrics."""
import json
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
ART=ROOT/'artifacts'
g1=ART/'g1-native-seed42-r2'
balance=ART/'pendulum-native-seed43-host-r2'
result=json.loads((balance/'result.json').read_text())
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
if not Path(FONT).exists():
    from matplotlib.font_manager import findfont
    FONT=findfont('DejaVu Sans')
GREEN=(104,237,187)

def text(im,xy,value,size=25,fill='white'):
    ImageDraw.Draw(im).text(xy,value,font=ImageFont.truetype(FONT,size),fill=fill)

def base(title):
    im=Image.new('RGB',(1280,720),(8,18,27))
    text(im,(35,20),'GPUFree',49,GREEN)
    text(im,(313,40),'Robotics Lab | Real MTT S4000 experiments',23)
    text(im,(35,108),title,29)
    text(im,(35,684),'GPUFree Pod  |  MUSA physics + PPO  |  CPU Mesa rendering',17,(148,181,194))
    return im

def frames(path,size):
    with imageio.get_reader(path) as reader:
        return [Image.fromarray(frame).resize(size) for frame in reader]

g1clip=frames(g1/'after.mp4',(900,506))
before=frames(balance/'before.mp4',(590,332))
after=frames(balance/'after.mp4',(590,332))
curve=Image.open(ART/'figures/native-training-curves.png').convert('RGB').resize((1160,387))
out=ART/'gpufree-musa-robotics-demo.mp4'
with imageio.get_writer(out,fps=25,codec='libx264',quality=8,macro_block_size=2) as writer:
    for index in range(100):
        im=base('Train robots in your browser on GPUFree')
        im.paste(g1clip[index%len(g1clip)].resize((800,450)) ,(35,165))
        text(im,(865,195),'Unitree G1',29,GREEN)
        text(im,(865,250),'29 actuators',23)
        text(im,(865,292),'Native MUSA',23)
        text(im,(865,334),'contact physics',23)
        text(im,(865,420),'G1 still falls.',23,(255,214,147))
        text(im,(865,457),'Walking not',23,(255,214,147))
        text(im,(865,494),'learned yet.',23,(255,214,147))
        text(im,(35,635),'Recorded evaluation clip repeated; no pretrained walking controller.',21)
        writer.append_data(np.asarray(im))
    for index in range(250):
        im=base('From random weights to a learned balance policy')
        text(im,(35,161),'BEFORE | random policy, short clip repeated',18)
        text(im,(654,161),'AFTER | trained in this GPUFree experiment',18,GREEN)
        im.paste(before[index%len(before)],(35,202))
        im.paste(after[min(index,len(after)-1)],(654,202))
        text(im,(35,558),f"131,072 real transitions | native MUSA physics and MUSA gradients",24)
        mean=sum(result['trained_lengths'])/len(result['trained_lengths'])
        text(im,(35,604),f"Independent evaluation: mean length {mean:.1f} / 1,000 steps",25,GREEN)
        writer.append_data(np.asarray(im))
        if index==140:im.save(ART/'gpufree-musa-demo-preview.jpg',quality=94)
    for index in range(150):
        im=base('Keep the curves, code, weights and failed attempts')
        im.paste(curve,(35,174))
        text(im,(35,596),'Real PPO optimization. Reproducible source and dependency versions.',23)
        text(im,(35,637),'G1 locomotion remains unfinished; two upstream collision tests still fail.',21,(255,214,147))
        writer.append_data(np.asarray(im))
    for index in range(125):
        im=base('Open GPUFree. Run the notebook. Inspect every result.')
        text(im,(76,236),'GPUFree',91,GREEN)
        text(im,(83,380),'Browser + Pod + Reproducible Robotics',36)
        text(im,(83,458),'Verified on this S4000 Pod',28)
        text(im,(83,512),'Fresh-image onboarding is the next acceptance step.',23,(169,194,204))
        writer.append_data(np.asarray(im))

(ART/'gpufree-musa-robotics-demo.srt').write_text('''1
00:00:00,000 --> 00:00:04,000
在 GPUFree 浏览器里，用国产 S4000 做机器人实验。
G1 原生接触物理已跑通；当前策略仍会跌倒。

2
00:00:04,000 --> 00:00:09,000
倒立摆从随机权重开始，真实完成 131072 次采样。
物理、策略与反向传播均使用 MUSA。

3
00:00:09,000 --> 00:00:14,000
画面来自本轮训练的真实评估轨迹。
CPU Mesa 负责渲染，训练曲线与权重全部留存。

4
00:00:14,000 --> 00:00:20,000
源码、依赖版本、失败记录、原始数据均可核对。
G1 尚未学会行走，仍有两项上游碰撞测试失败。

5
00:00:20,000 --> 00:00:25,000
GPUFree 算力自由：在浏览器打开机器人训练实验。
本次 Pod 已验证，新镜像开箱体验仍待验收。
''')
print(out)
```

</details>

## scripts/make_walking_demo.py

SHA256：`c17c07e70b7265901f20aaa66ff4174813d63303e2f06c28d162465f1eff6af8`

<details>
<summary>展开完整源码</summary>

```python
"""Label the actual ten-second evaluation video with GPUFree provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]

def font(size,bold=False):
    candidates=([Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'),Path('/System/Library/Fonts/Supplemental/Arial Bold.ttf')]
                if bold else [Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'),Path('/System/Library/Fonts/Supplemental/Arial.ttf')])
    return ImageFont.truetype(str(next(p for p in candidates if p.exists())),size)

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--out',required=True)
    p.add_argument('--evaluation',help='Independent native MUSA evaluation; required for scratch results')
    a=p.parse_args();run=ROOT/a.run;dest=ROOT/a.out;dest.parent.mkdir(parents=True,exist_ok=True)
    assert not dest.exists(),'Choose a new output path'
    result=json.loads((run/'result.json').read_text())
    scratch=not result['pretrained_weights']
    source=ROOT/a.evaluation if a.evaluation else run;label='reloaded' if a.evaluation else 'after'
    verified=json.loads((source/'result.json').read_text())
    assert verified['walking_10s_episodes_passed']==10
    if scratch:
        assert a.evaluation,'Scratch demo must use independent native physics evidence'
        proof=json.loads((source/'independent-verification.json').read_text())
        assert proof['from_random_weights_walking_achieved'] and proof['native_physics_time_checked']
        assert verified['saved_policy_state_sha256']==result['after_sha256']
    q=np.load(source/f'{label}-trajectory.npz')['qpos'];assert q.shape==(500,36)
    reader=imageio.get_reader(source/f'{label}.mp4');fps=float(reader.get_meta_data()['fps']);assert abs(fps-25)<1e-6
    note=('Official pretrained base controller retained' if result['pretrained_weights'] else 'Random-init policy; no pretrained actor')
    method='Native MUSA physics + actual PPO residual fine-tuning' if not scratch else 'Random-init PPO on S4000 | Native MUSA physics evaluation'
    if scratch:
        lineage=json.loads((run/'scratch-lineage-verification.json').read_text())
        mixed=any(json.loads((ROOT/row['run']/'arguments.json').read_text()).get('physics')=='cpu' for row in lineage['root_to_final'])
        if mixed:note='CPU physics curriculum; all policy updates on MUSA'
    frames=0
    with imageio.get_writer(dest,fps=25,codec='libx264',macro_block_size=2,quality=8) as writer:
        for frame in reader:
            canvas=Image.new('RGB',(1280,800),'#08141e');canvas.paste(Image.fromarray(frame).resize((960,540)),(160,145))
            draw=ImageDraw.Draw(canvas)
            for xy,text,size,color,bold in [((42,14),'GPUFree',52,'#66edbb',True),((360,35),'ROBOTICS LAB / MTT S4000',21,'#c5dbe1',False),
                    ((42,86),'G1: learned walking from random weights' if scratch else 'G1: 10 seconds of real walking',31,'#eef9f7',True),((42,688),method,22,'#c5dbe1',False),
                    ((42,735),note+' | 25 fps | 1x speed',19,'#a8c8d1',False)]:
                draw.text(xy,text,font=font(size,bold),fill=color)
            writer.append_data(np.asarray(canvas));frames+=1
            if frames==125:canvas.save(dest.with_suffix('.jpg'),quality=94)
    reader.close();assert frames==250,'The input must be the complete ten-second evaluation'
    (dest.with_suffix('.srt')).write_text('1\n00:00:00,000 --> 00:00:03,000\nGPUFree · MTT S4000：G1 连续十秒行走实测\n\n2\n00:00:03,000 --> 00:00:06,000\n'+('官方预训练基策略冻结，MUSA 上真实 PPO 残差微调' if result['pretrained_weights'] else '从随机权重开始，在 MUSA 上执行真实 PPO 训练')+'\n\n3\n00:00:06,000 --> 00:00:10,000\n训练后 10/10 回合走满十秒，原始评估轨迹一倍速播放\n')
    metadata={'frames':frames,'fps':25,'seconds':frames/25,'training_run':str(run.relative_to(ROOT)),
              'source_evaluation':str(source.relative_to(ROOT)),'training_type':result['training_type'],
              'training_method_label':method,'provenance_label':note,'output':str(dest.relative_to(ROOT)),
              'source_files_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in [run/'policy.zip',source/f'{label}-trajectory.npz',source/f'{label}.mp4']}}
    dest.with_suffix('.metadata.json').write_text(json.dumps(metadata,indent=2));print(json.dumps(metadata))

if __name__=='__main__':main()
```

</details>

## scripts/native_benchmark.py

SHA256：`a7b5b6e4fdcb6b5c860c2bccba32674bbebdf95670d744954c64a328fb29b77a`

<details>
<summary>展开完整源码</summary>

```python
"""G1 passive physics throughput: same model/options, five independent trials.

No policy, reward, observation transfer, reset loop or rendering is timed.
Graph stress is excluded after recorded failures; see docs/failures.md.
Run after all training jobs finish. This is not locomotion-training throughput.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import time
import axinfra as ax
import mujoco
import mujoco_warp.musa_api as mjw
import numpy as np
from native_smoke import load_model

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument("--out",required=True)
p.add_argument("--steps",type=int,default=256)
p.add_argument("--trials",type=int,default=5)
args=p.parse_args()
out=ROOT/args.out;out.mkdir(parents=True,exist_ok=False)
cpu,initial,model_path=load_model("g1")
rows=[]

def cpu_rollout(data, steps):
    for _ in range(steps): mujoco.mj_step(cpu,data)

for worlds in (1,8,32,128):
    workers=min(worlds,16)
    seconds=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for trial in range(args.trials):
            states=[mujoco.MjData(cpu) for _ in range(worlds)]
            for state in states:
                mujoco.mj_resetDataKeyframe(cpu,state,0)
                mujoco.mj_forward(cpu,state)
                state.qacc_warmstart[:]=state.qacc
            list(pool.map(lambda state:cpu_rollout(state,16),states))
            start=time.perf_counter()
            list(pool.map(lambda state:cpu_rollout(state,args.steps),states))
            seconds.append(time.perf_counter()-start)
        finite=all(np.isfinite(state.qpos).all() for state in states)
    row={"backend":"CPU MuJoCo","worlds":worlds,"cpu_threads":workers,
         "seconds":seconds,"median_physics_steps_per_second":worlds*args.steps/statistics.median(seconds),
         "all_worlds_finite":bool(finite)}
    rows.append(row);print(json.dumps(row),flush=True)
    assert finite
    (out/"progress.json").write_text(json.dumps(rows,indent=2))

mjw.init()
with ax.ScopedDevice("musa:0"):
    model=mjw.put_model(cpu)
    model.opt.gpufree_host_early_exit=False
    for mode in ("direct",):
        for worlds in (1,8,32,128,512,2048):
            seconds=[]; preparation=[]
            for trial in range(args.trials):
                prepare_start=time.perf_counter()
                state=mjw.put_data(cpu,initial,nworld=worlds,nconmax=128,njmax=512)
                for _ in range(16): mjw.step(model,state)
                ax.synchronize()
                capture=None
                if mode=="graph":
                    with ax.ScopedCapture() as capture: mjw.step(model,state)
                preparation.append(time.perf_counter()-prepare_start)
                ax.synchronize()
                start=time.perf_counter()
                for _ in range(args.steps):
                    if mode=="graph": ax.capture_launch(capture.graph)
                    else: mjw.step(model,state)
                ax.synchronize()
                seconds.append(time.perf_counter()-start)
                qpos=state.qpos.numpy()
                assert np.isfinite(qpos).all()
            np.savez_compressed(out/f"{mode}-{worlds}-final.npz",qpos=qpos)
            row={"backend":"native MUSA "+mode,"worlds":worlds,"seconds":seconds,
                 "preparation_seconds":preparation,
                 "median_physics_steps_per_second":worlds*args.steps/statistics.median(seconds),
                 "all_worlds_finite":True,"final_total_contacts":int(state.nacon.numpy()[0]),
                 "contact_capacity":state.naconmax,"state_device":str(state.qpos.device)}
            rows.append(row);print(json.dumps(row),flush=True)
            (out/"progress.json").write_text(json.dumps(rows,indent=2))
            del capture

report={"model":str(model_path),"mujoco":mujoco.__version__,"steps_per_trial":args.steps,
        "warmup_steps":16,"trials":args.trials,"timestep":cpu.opt.timestep,
        "solver_iterations":cpu.opt.iterations,"ls_iterations":cpu.opt.ls_iterations,
        "integrator":int(cpu.opt.integrator),"rows":rows,
        "scope":"Passive fixed home control; robot can fall. Physics only, excludes policy/reward/observation/reset/render. CPU and GPU use MuJoCo 3.4.0 and identical G1 options.",
        "concurrency":"Run only after other experiment GPU jobs have exited"}
(out/"result.json").write_text(json.dumps(report,indent=2))
```

</details>

## scripts/native_graph_check.py

SHA256：`70afedcb8058d635e0fd48a4d84704f34ee18a9a894870b44d4dfeda8de55dfc`

<details>
<summary>展开完整源码</summary>

```python
"""Check direct dispatch versus graph capture from identical initial states."""
import json
import argparse
from pathlib import Path
import axinfra as ax
import mujoco_warp.musa_api as mjw
import numpy as np
from native_smoke import load_model

root = Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument("--scene",choices=["pendulum","g1"],default="g1")
args=p.parse_args()
mjw.init()
rows = []
with ax.ScopedDevice("musa:0"):
    for scene in (args.scene,):
        cpu, initial, _ = load_model(scene)
        model = mjw.put_model(cpu)
        direct = mjw.put_data(cpu, initial, nworld=8, nconmax=128, njmax=512)
        captured = mjw.put_data(cpu, initial, nworld=8, nconmax=128, njmax=512)
        mjw.step(model, direct)
        mjw.step(model, captured)
        ax.synchronize()
        # put_data clears the vendor temporary-array cache. Warm these exact
        # data objects; allocating another state here would invalidate warmup.
        print("GPUFree capturing one step: "+scene,flush=True)
        with ax.ScopedCapture() as capture:
            for _ in range(1):
                mjw.step(model, captured)
        for _ in range(20):
            for _ in range(1): mjw.step(model, direct)
            ax.capture_launch(capture.graph)
        ax.synchronize()
        a, b = direct.qpos.numpy(), captured.qpos.numpy()
        row = {"scene":scene,"worlds":8,"steps":21,
               "qpos_max_abs_difference":float(np.max(np.abs(a-b))),
               "qpos_allclose":bool(np.allclose(a,b,atol=5e-5,rtol=5e-5)),
               "all_finite":bool(np.isfinite(b).all()),
               "native_contacts":int(captured.nacon.numpy()[0])}
        rows.append(row)
        print(json.dumps(row),flush=True)
        assert row["qpos_allclose"] and row["all_finite"]
(root/f"artifacts/native-graph-check-{args.scene}.json").write_text(json.dumps(rows,indent=2))
```

</details>

## scripts/native_smoke.py

SHA256：`8dcf567527eefb7c232553c81e521873abe22d8505a76605bc500c8bb01d2aef`

<details>
<summary>展开完整源码</summary>

```python
#!/usr/bin/env python3
"""Prove native MUSA simulation ownership and compare the first CPU step."""
import argparse
import json
import os
from pathlib import Path
import time
import axinfra as ax
import gymnasium as gym
import mujoco
import mujoco_warp.musa_api as mjw
import numpy as np
import torch
import torch_musa

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = Path(os.environ.get("GPUFREE_REFERENCE_LAB", str(ROOT / "reference")))


def load_model(name):
    if name == "g1":
        path = REFERENCE / "sources/menagerie/unitree_g1/scene_mjx.xml"
    elif name == "humanoid":
        path = ROOT / "sources/mujoco_warp_musa_c/benchmark/humanoid/humanoid.xml"
    elif name == "pendulum":
        path = Path(gym.__file__).parent / "envs/mujoco/assets/inverted_pendulum.xml"
    else:
        raise ValueError(name)
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    if model.nkey:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    data.qacc_warmstart[:] = data.qacc
    return model, data, path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", choices=["g1", "humanoid", "pendulum"], default="g1")
    p.add_argument("--worlds", type=int, default=1)
    p.add_argument("--steps", type=int, default=256)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    assert torch.musa.is_available()
    mjw.init()
    with ax.ScopedDevice("musa:0"):
        model, cpu, path = load_model(a.scene)
        m = mjw.put_model(model)
        d = mjw.put_data(model, cpu, nworld=a.worlds, nconmax=128, njmax=512)
        view = ax.to_torch(d.qpos)
        assert view.device.type == "musa"
        assert view.data_ptr() == d.qpos.ptr
        trajectory, contacts = [], []
        start = time.perf_counter()
        for i in range(a.steps):
            mujoco.mj_step(model, cpu)
            mjw.step(m, d)
            ax.synchronize()
            qpos = d.qpos.numpy()[0]
            qvel = d.qvel.numpy()[0]
            if i == 0:
                first = {"qpos_max_abs_error": float(np.max(np.abs(qpos - cpu.qpos))),
                         "qvel_max_abs_error": float(np.max(np.abs(qvel - cpu.qvel))),
                         "atol": 0.0005, "rtol": 0.0005,
                         "qpos_allclose": bool(np.allclose(qpos, cpu.qpos, atol=0.0005, rtol=0.0005)),
                         "qvel_allclose": bool(np.allclose(qvel, cpu.qvel, atol=0.0005, rtol=0.0005))}
            trajectory.append(qpos)
            contacts.append(int(d.nacon.numpy()[0]))
        elapsed = time.perf_counter() - start
        trajectory = np.asarray(trajectory)
        np.savez_compressed(out / "trajectory.npz", qpos=trajectory, cpu_final_qpos=cpu.qpos.copy(), contacts=contacts)
        report = {"scene": a.scene, "model_path": str(path), "mujoco": mujoco.__version__,
                  "worlds": a.worlds, "steps": a.steps, "sim_seconds": a.steps * model.opt.timestep,
                  "physics": "MooreThreads native C++/MUSA kernels via mujoco_warp.musa_api",
                  "state_device": str(d.qpos.device), "torch_view_device": str(view.device),
                  "zero_copy_pointer_equal": view.data_ptr() == d.qpos.ptr,
                  "state_shape": list(d.qpos.shape), "nq": model.nq, "nv": model.nv, "nu": model.nu,
                  "all_worlds_finite": bool(torch.isfinite(view).all().item()),
                  "first_step_cpu_comparison": first, "finite": bool(np.isfinite(trajectory).all()),
                  "max_total_contacts": max(contacts), "last_total_contacts": contacts[-1],
                  "multi_step_qpos_max_abs_error": float(np.max(np.abs(trajectory[-1] - cpu.qpos))),
                  "wall_seconds_including_cpu_reference_and_copies": elapsed,
                  "gait_training": False}
        (out / "result.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)
        assert report["finite"] and report["all_worlds_finite"] and first["qpos_allclose"] and first["qvel_allclose"]


if __name__ == "__main__":
    main()
```

</details>

## scripts/native_train.py

SHA256：`960424dcb9dd4bff829cb3b77c3741e46a2b88aa4c3399bbc53f10ce5fb4c523`

<details>
<summary>展开完整源码</summary>

```python
#!/usr/bin/env python3
"""True PPO training with native MUSA physics and a MUSA policy."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import shutil
import axinfra as ax
import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
import torch_musa
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.evaluation import evaluate_policy
from native_vecenv import NativeMusaVecEnv

ROOT = Path(__file__).resolve().parents[1]


def digest(policy):
    return hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in policy.parameters())).hexdigest()


class Metrics(BaseCallback):
    def __init__(self, out):
        super().__init__(); self.out = out; self.start = time.perf_counter()

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        episodes = list(self.model.ep_info_buffer)
        row = {"steps":self.num_timesteps,"elapsed_seconds":time.perf_counter()-self.start,
               "mean_episode_return":float(np.mean([e["r"] for e in episodes])) if episodes else None,
               "mean_episode_length":float(np.mean([e["l"] for e in episodes])) if episodes else None,
               "optimization_epochs":self.model._n_updates,
               "policy_device":str(self.model.device),"physics":"native MUSA",
               "musa_allocated_bytes":torch.musa.memory_allocated(),
               **{k:float(v) for k,v in self.model.logger.name_to_value.items() if k.startswith("train/") and np.isscalar(v)}}
        with (self.out / "metrics.jsonl").open("a") as f: f.write(json.dumps(row)+"\n")
        (self.out / "progress.json").write_text(json.dumps(row,indent=2))
        self.model.save(self.out / "latest-policy")
        from dashboard import build
        build()
        print(json.dumps(row),flush=True)


def record(model, env, out, label):
    env.seed(777)
    obs = env.reset()
    mjd = mujoco.MjData(env.model)
    env.model.vis.global_.offwidth = 960
    env.model.vis.global_.offheight = 540
    env.model.vis.quality.shadowsize = 1024
    renderer = mujoco.Renderer(env.model, height=540, width=960)
    camera = mujoco.MjvCamera()
    if env.task == "g1":
        camera.distance=2.6; camera.azimuth=135; camera.elevation=-14; camera.lookat[:]=[0,0,.7]
    else:
        mujoco.mjv_defaultFreeCamera(env.model, camera)
    control_dt = env.frame_skip * env.model.opt.timestep
    stride = max(1,round(1/(25*control_dt)))
    fps = 1/(stride*control_dt)
    poses = []
    score = 0
    with imageio.get_writer(out/f"{label}.mp4",fps=fps,codec="libx264",macro_block_size=2) as writer:
        for index in range(max(1,round(8/control_dt))):
            actions,_ = model.predict(obs,deterministic=True)
            obs,rewards,done,infos = env.step(actions)
            qpos = infos[0]["terminal_qpos"] if done[0] else env.qpos[0].cpu().numpy().copy()
            poses.append(qpos)
            score += float(rewards[0])
            if index % stride == 0:
                mjd.qpos[:] = qpos
                mujoco.mj_forward(env.model,mjd)  # CPU render preparation, including forward computation; no CPU integration
                renderer.update_scene(mjd,camera=camera)
                writer.append_data(renderer.render())
            if done[0]: break
    renderer.close()
    np.savez_compressed(out/f"{label}-trajectory.npz",qpos=poses)
    return {"return":score,"control_steps":len(poses),"sim_seconds":len(poses)*control_dt,"video_fps":fps,"seed":777}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--task",choices=["pendulum","g1"],default="pendulum")
    p.add_argument("--steps",type=int,default=131072)
    p.add_argument("--worlds",type=int,default=16)
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--out",required=True)
    p.add_argument("--graph",action="store_true",help="Use a verified one-physics-step MUSA graph")
    p.add_argument("--host-early-stop",action="store_true",help="Pendulum direct mode only: stop after native convergence")
    a=p.parse_args()
    out=ROOT/a.out; out.mkdir(parents=True,exist_ok=False)
    (out/"code").mkdir()
    for file in ("native_train.py","native_vecenv.py","native_smoke.py"):
        shutil.copy2(ROOT/"scripts"/file,out/"code"/file)
    (out/"arguments.json").write_text(json.dumps(vars(a),indent=2))
    torch.set_num_threads(1)
    env=NativeMusaVecEnv(a.task,a.worlds,use_graph=a.graph,host_early_stop=a.host_early_stop)
    cpu_step_calls = 0
    original_cpu_step = mujoco.mj_step
    def audit_cpu_step(*args,**kwargs):
        nonlocal cpu_step_calls
        cpu_step_calls += 1
        return original_cpu_step(*args,**kwargs)
    mujoco.mj_step = audit_cpu_step
    model=PPO("MlpPolicy",env,device="musa",n_steps=128,batch_size=256,n_epochs=a.epochs,seed=a.seed,
              learning_rate=0.0003,verbose=0,tensorboard_log=str(out/"tensorboard"))
    assert all(p.device.type=="musa" for p in model.policy.parameters())
    before=digest(model.policy)
    env.seed(20261128); env.reset()
    baseline=evaluate_policy(model,env,n_eval_episodes=10,deterministic=True,return_episode_rewards=True,warn=False)
    baseline=([float(x) for x in baseline[0]],[int(x) for x in baseline[1]])
    (out/"baseline.json").write_text(json.dumps({"returns":baseline[0],"lengths":baseline[1]},indent=2))
    before_video=record(model,env,out,"before")
    env.clear_profile()
    env.seed(a.seed)
    start=time.perf_counter()
    model.learn(a.steps,callback=Metrics(out),tb_log_name="native-musa-ppo")
    torch.musa.synchronize(); ax.synchronize(); elapsed=time.perf_counter()-start
    training_profile = dict(env.profile)
    after=digest(model.policy)
    env.seed(20261128); env.reset()
    trained=evaluate_policy(model,env,n_eval_episodes=10,deterministic=True,return_episode_rewards=True,warn=False)
    trained=([float(x) for x in trained[0]],[int(x) for x in trained[1]])
    model.save(out/"policy")
    after_video=record(model,env,out,"after")
    summary={"task":a.task,"seed":a.seed,"pretrained_weights":False,"timesteps":model.num_timesteps,
             "worlds":a.worlds,"physics":"native MUSA MuJoCo kernels","policy_device":str(model.device),
             "physics_state_devices":[str(env.d.qpos.device),str(env.d.qvel.device),str(env.d.ctrl.device)],
             "zero_copy_state_pointer_equal":env.qpos.data_ptr()==env.d.qpos.ptr,
             "host_work":"Python scheduling, NumPy VecEnv observation/action boundary, evaluation and CPU Mesa rendering",
             "cpu_dynamics_integration":False,"mujoco":mujoco.__version__,
             "audited_cpu_mj_step_calls":cpu_step_calls,"graph_capture":a.graph,
             "host_early_stop":a.host_early_stop,
             "environment_wall_profile":training_profile,
             "profile_note":"Wall-clock stages include Python dispatch and synchronization; these are not pure GPU kernel timings",
             "wall_seconds":elapsed,"training_transitions_per_second":model.num_timesteps/elapsed,
             "optimization_epochs":model._n_updates,
             "adam_step_counters":sorted({int(s["step"].item()) for s in model.policy.optimizer.state.values()}),
             "before_sha256":before,"after_sha256":after,"parameters_changed":before!=after,
             "parameter_devices":sorted({str(p.device) for p in model.policy.parameters()}),
             "gradient_devices":sorted({str(p.grad.device) for p in model.policy.parameters() if p.grad is not None}),
             "baseline_returns":baseline[0],"baseline_lengths":baseline[1],
             "trained_returns":trained[0],"trained_lengths":trained[1],
             "evaluation_seed":20261128,"evaluation_episodes":10,
             "before_video":before_video,"after_video":after_video,
             "g1_walking_learned":False if a.task=="g1" else None}
    (out/"result.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)
    assert summary["parameters_changed"]
    from dashboard import build
    build()
    env.close()


if __name__=="__main__": main()
```

</details>

## scripts/native_vecenv.py

SHA256：`2246b4fbaa1d3d298708679065f2073c453a79cf57deb709c04e77b9962a21f4`

<details>
<summary>展开完整源码</summary>

```python
"""SB3 adapter: native MUSA physics, with explicit host transfers at VecEnv API.

CPU handles Python scheduling and the NumPy API boundary. Physics state and
control remain native MUSA arrays. This does not claim a transfer-free pipeline.
"""
from pathlib import Path
import time
import axinfra as ax
import gymnasium as gym
from gymnasium import spaces
import mujoco
import mujoco_warp.musa_api as mjw
import numpy as np
import torch
from stable_baselines3.common.vec_env import VecEnv
from native_smoke import load_model


class NativeMusaVecEnv(VecEnv):
    def __init__(self, task="pendulum", worlds=16, use_graph=False, host_early_stop=False):
        if host_early_stop and (task!="pendulum" or use_graph):
            raise ValueError("Host early stop is validated only for pendulum direct dispatch")
        self.task = task
        self.render_mode = None
        self.rng = np.random.default_rng(42)
        # Establish the PyTorch primary context before creating/wrapping ax arrays.
        # Native context scopes must restore a live context for DLPack handoff.
        torch.zeros(1, device="musa")
        torch.musa.synchronize()
        mjw.init()
        self.model, initial, self.path = load_model(task)
        self.initial_qpos = initial.qpos.copy()
        self.initial_ctrl = initial.ctrl.copy()
        with ax.ScopedDevice("musa:0"):
            self.m = mjw.put_model(self.model)
            self.m.opt.gpufree_host_early_exit = host_early_stop
            self.d = mjw.put_data(self.model, initial, nworld=worlds, nconmax=128, njmax=512)
            self.qpos = ax.to_torch(self.d.qpos)
            self.qvel = ax.to_torch(self.d.qvel)
            self.ctrl = ax.to_torch(self.d.ctrl)
        assert self.qpos.device.type == self.qvel.device.type == self.ctrl.device.type == "musa"
        self.home = torch.tensor(self.initial_qpos, device="musa", dtype=torch.float32)
        self.home_ctrl = torch.tensor(self.initial_ctrl, device="musa", dtype=torch.float32)
        self.returns = np.zeros(worlds, dtype=np.float64)
        self.lengths = np.zeros(worlds, dtype=np.int64)
        self.actions = np.zeros((worlds, self.model.nu), dtype=np.float32)
        self.last_actions = torch.zeros((worlds, self.model.nu), device="musa")
        self.frame_skip = 2 if task == "pendulum" else 5
        self.native_torch_stream = ax.stream_from_torch(torch.musa.current_stream())
        if task == "pendulum":
            observation_space = spaces.Box(-np.inf, np.inf, (4,), np.float32)
            action_space = spaces.Box(-3.0, 3.0, (1,), np.float32)
        else:
            observation_space = spaces.Box(-np.inf, np.inf, (self.model.nq - 2 + self.model.nv + 1,), np.float32)
            action_space = spaces.Box(-1.0, 1.0, (self.model.nu,), np.float32)
        super().__init__(worlds, observation_space, action_space)
        self.graph = None
        if use_graph:
            with ax.ScopedDevice("musa:0"):
                mjw.step(self.m,self.d)
                ax.synchronize()
                with ax.ScopedCapture() as capture:
                    mjw.step(self.m,self.d)
                self.graph = capture.graph
        self.clear_profile()

    def clear_profile(self):
        self.profile = {"vector_steps":0,"action_upload_and_control_s":0.0,
                        "native_dispatch_and_sync_s":0.0,"reward_observation_and_download_s":0.0,
                        "terminal_reset_s":0.0,"total_vecenv_step_s":0.0}

    def observation_tensor(self):
        if self.task == "pendulum":
            return torch.cat((self.qpos, self.qvel), dim=1)
        command = torch.full((self.num_envs, 1), 0.4, device="musa")
        return torch.cat((self.qpos[:, 2:], self.qvel, command), dim=1).clamp(-100, 100)

    def reset_selected(self, selected):
        selected = np.asarray(selected, dtype=bool)
        if not selected.any():
            return
        mask = torch.tensor(selected, device="musa", dtype=torch.bool)
        torch.musa.synchronize()
        with ax.ScopedDevice("musa:0"):
            mjw.reset_data(self.m, self.d, reset=ax.from_torch(mask))
        ax.synchronize()
        noise = self.rng.uniform(-0.01, 0.01, (int(selected.sum()), self.model.nq)).astype(np.float32)
        if self.task != "pendulum":
            noise[:, :7] = 0
        self.qpos[mask] = self.home + torch.tensor(noise, device="musa")
        self.qvel[mask] = 0
        if self.task == "pendulum":
            velocity_noise = self.rng.uniform(-0.01, 0.01, (int(selected.sum()), self.model.nv)).astype(np.float32)
            self.qvel[mask] = torch.tensor(velocity_noise, device="musa")
        self.ctrl[mask] = self.home_ctrl
        self.last_actions[mask] = 0
        self.returns[selected] = 0
        self.lengths[selected] = 0
        torch.musa.synchronize()

    def reset(self):
        if self._seeds[0] is not None:
            self.rng = np.random.default_rng(self._seeds[0])
        self.reset_selected(np.ones(self.num_envs, dtype=bool))
        self._reset_seeds()
        self._reset_options()
        return self.observation_tensor().cpu().numpy().astype(np.float32)

    def step_async(self, actions):
        self.actions = np.asarray(actions, dtype=np.float32)

    def step_wait(self):
        started = time.perf_counter()
        action = torch.tensor(self.actions, device="musa")
        if self.task == "pendulum":
            self.ctrl.copy_(action.clamp(-3, 3))
        else:
            low = torch.tensor(self.model.actuator_ctrlrange[:, 0], device="musa", dtype=torch.float32)
            high = torch.tensor(self.model.actuator_ctrlrange[:, 1], device="musa", dtype=torch.float32)
            self.ctrl.copy_(torch.maximum(torch.minimum(self.home_ctrl + 0.25 * action, high), low))
        torch.musa.synchronize()
        physics_started = time.perf_counter()
        with ax.ScopedDevice("musa:0"):
            for _ in range(self.frame_skip):
                if self.graph is None:
                    mjw.step(self.m, self.d)
                else:
                    ax.capture_launch(self.graph)
        ax.synchronize()
        physics_finished = time.perf_counter()
        finite = torch.isfinite(self.qpos).all(dim=1) & torch.isfinite(self.qvel).all(dim=1)
        if self.task == "pendulum":
            healthy = finite & (self.qpos[:, 1].abs() <= 0.2)
            reward = healthy.float()
        else:
            upright = 1 - 2 * (self.qpos[:, 4].square() + self.qpos[:, 5].square())
            healthy = finite & (self.qpos[:, 2] > 0.45) & (self.qpos[:, 2] < 1.3) & (upright > 0.3)
            reward = torch.exp(-(self.qvel[:, 0] - 0.4).square() / 0.25) + 0.2 * upright - 0.005 * action.square().sum(dim=1) - 0.01 * (action - self.last_actions).square().sum(dim=1) - 0.0001 * self.qvel[:, 6:].square().sum(dim=1)
        self.last_actions.copy_(action)
        obs = self.observation_tensor().cpu().numpy().astype(np.float32)
        rewards = reward.cpu().numpy().astype(np.float32)
        terminated = (~healthy).cpu().numpy()
        self.lengths += 1
        self.returns += rewards
        truncated = self.lengths >= 1000
        done = terminated | truncated
        infos = []
        for index in range(self.num_envs):
            info = {"TimeLimit.truncated": bool(truncated[index] and not terminated[index]), "physics": "native MUSA"}
            if done[index]:
                info["terminal_observation"] = obs[index].copy()
                info["terminal_qpos"] = self.qpos[index].cpu().numpy().copy()
                info["episode"] = {"r": float(self.returns[index]), "l": int(self.lengths[index])}
            infos.append(info)
        reset_started = time.perf_counter()
        self.reset_selected(done)
        if done.any():
            obs = self.observation_tensor().cpu().numpy().astype(np.float32)
        finished = time.perf_counter()
        self.profile["vector_steps"] += 1
        self.profile["action_upload_and_control_s"] += physics_started-started
        self.profile["native_dispatch_and_sync_s"] += physics_finished-physics_started
        self.profile["reward_observation_and_download_s"] += reset_started-physics_finished
        self.profile["terminal_reset_s"] += finished-reset_started
        self.profile["total_vecenv_step_s"] += finished-started
        return obs, rewards, done, infos

    def get_attr(self, name, indices=None):
        return [getattr(self, name) for _ in self._get_indices(indices)]

    def set_attr(self, name, value, indices=None):
        setattr(self, name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [getattr(self, method_name)(*args, **kwargs) for _ in self._get_indices(indices)]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]

    def close(self):
        ax.synchronize()
```

</details>

## scripts/numeric_control_check.py

SHA256：`9ecccbccdb01b549dd4d86142e61fada2c9f6d362efabbe403890e30b40548fa`

<details>
<summary>展开完整源码</summary>

```python
"""Nonzero-control, joint-limit and host-exit equivalence checks."""
import json
from pathlib import Path
import axinfra as ax
import mujoco
import mujoco_warp.musa_api as mjw
import numpy as np
from native_smoke import load_model

root=Path(__file__).resolve().parents[1]
mjw.init()
rows=[]
with ax.ScopedDevice("musa:0"):
    for scene in ("pendulum","g1"):
        cpu,initial,_=load_model(scene)
        rng=np.random.default_rng(31415)
        if scene=="pendulum":
            initial.qpos[:]=[.95,.05]  # force can activate the slider joint limit
            initial.qvel[:]=[.2,-.1]
        else:
            initial.qpos[7:]+=rng.uniform(-.02,.02,cpu.nq-7)
            initial.qvel[:]=rng.uniform(-.02,.02,cpu.nv)
        mujoco.mj_forward(cpu,initial)
        initial.qacc_warmstart[:]=initial.qacc
        model=mjw.put_model(cpu)
        original=mjw.put_data(cpu,initial,nworld=1,nconmax=128,njmax=512)
        early=mjw.put_data(cpu,initial,nworld=1,nconmax=128,njmax=512)
        control_base=initial.ctrl.copy()
        cpu_qpos=[];native_qpos=[];early_qpos=[];errors=[]
        for step in range(64):
            action=control_base+rng.uniform(-.15,.15,cpu.nu)
            if scene=="pendulum":action[:]=.15+np.sin(step*.2)*.2
            initial.ctrl[:]=action
            original.ctrl.assign(np.asarray([action],dtype=np.float32))
            early.ctrl.assign(np.asarray([action],dtype=np.float32))
            mujoco.mj_step(cpu,initial)
            model.opt.gpufree_host_early_exit=False
            mjw.step(model,original)
            model.opt.gpufree_host_early_exit=True
            mjw.step(model,early)
            ax.synchronize()
            a=original.qpos.numpy()[0];b=early.qpos.numpy()[0]
            cpu_qpos.append(initial.qpos.copy());native_qpos.append(a.copy());early_qpos.append(b.copy())
            errors.append(float(np.max(np.abs(a-b))))
            if step==0:
                first_pos=float(np.max(np.abs(a-initial.qpos)))
                first_vel=float(np.max(np.abs(original.qvel.numpy()[0]-initial.qvel)))
                assert np.allclose(a,initial.qpos,atol=5e-4,rtol=5e-4)
                assert np.allclose(original.qvel.numpy()[0],initial.qvel,atol=5e-4,rtol=5e-4)
        np.savez_compressed(root/f"artifacts/nonzero-control-{scene}.npz",cpu_qpos=cpu_qpos,native_qpos=native_qpos,early_qpos=early_qpos)
        row={"scene":scene,"steps":64,"nonzero_controls":True,"first_qpos_error":first_pos,"first_qvel_error":first_vel,
             "host_exit_max_qpos_difference":max(errors),"final_cpu_native_qpos_error":float(np.max(np.abs(a-initial.qpos))),
             "finite":bool(np.isfinite(native_qpos).all()),"last_constraint_count":int(original.nefc.numpy()[0])}
        rows.append(row);print(json.dumps(row),flush=True)
        (root/"artifacts/nonzero-control-check.json").write_text(json.dumps(rows,indent=2))
        assert row["finite"] and row["host_exit_max_qpos_difference"]<5e-5
(root/"artifacts/nonzero-control-check.json").write_text(json.dumps(rows,indent=2))
```

</details>

## scripts/package_delivery.py

SHA256：`8419a3e1a4206fad69240ee5db80f4be91a9628fdfee95589f5c15f781d626a8`

<details>
<summary>展开完整源码</summary>

```python
"""Create a scoped, checksummed source/evidence archive; omit env/build caches."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tarfile

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--out',required=True);args=p.parse_args()
out=Path(args.out).resolve();assert not out.exists(),str(out)
names=['README.md','THIRD_PARTY_NOTICES.md','requirements.txt','Browser_Lab.ipynb','Browser_Lab.executed.ipynb',
       'scripts','sources','reference','source-archives','sysroot','sysdeps/debs','packaging','docs','web','artifacts']
paths=set()
manifest_path=ROOT/'artifacts/file-manifest.json'
for name in names:
    item=ROOT/name
    assert item.exists(),name
    paths.add(item)
    if item.is_dir():paths.update(item.rglob('*'))
selected=[];entries=[]
for path in sorted(paths):
    relative=path.relative_to(ROOT)
    if relative==Path('artifacts/package-delivery.log') or path==manifest_path or '__pycache__' in relative.parts or path.name.startswith('._') or path.suffix=='.pyc' or path.name=='.DS_Store':continue
    selected.append(path)
    if path.is_symlink():
        assert path.resolve().is_relative_to(ROOT),str(relative)
        entries.append({'path':str(relative),'type':'symlink','target':os.readlink(path)})
    elif path.is_file():
        entries.append({'path':str(relative),'type':'file','bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
manifest_path.write_text(json.dumps({'scope':'Pinned source, private render dependencies, scripts and observed evidence. Excludes venv/build caches.','entries':entries},indent=2))
selected.append(manifest_path)
out.parent.mkdir(parents=True,exist_ok=True)
with tarfile.open(out,'w:gz',compresslevel=6,dereference=False) as package:
    for path in selected:package.add(path,arcname=str(path.relative_to(ROOT)),recursive=False)
digest=hashlib.sha256(out.read_bytes()).hexdigest()
out.with_suffix(out.suffix+'.sha256').write_text(digest+'  '+out.name+'\n')
print(json.dumps({'archive':str(out),'bytes':out.stat().st_size,'sha256':digest,'manifest_entries':len(entries)},indent=2))
```

</details>

## scripts/physics_benchmark_worker.py

SHA256：`d14d11a2175c59e84516a5861aa6b60260006f9e5540ad2e93cb23e58a4f33fa`

<details>
<summary>展开完整源码</summary>

```python
"""One configuration per process, using the proven training context lifecycle."""
import argparse,hashlib,json,statistics,time
from pathlib import Path
import axinfra as ax
import mujoco_warp.musa_api as mjw
import numpy as np
import torch
from native_vecenv import NativeMusaVecEnv

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--worlds',type=int,required=True)
p.add_argument('--mode',choices=['direct','graph'],required=True)
p.add_argument('--steps',type=int,default=256);p.add_argument('--trials',type=int,default=5)
p.add_argument('--out',required=True);args=p.parse_args()
out=ROOT/args.out;assert not out.exists(),str(out);out.parent.mkdir(parents=True,exist_ok=True)
start_setup=time.perf_counter()
env=NativeMusaVecEnv('g1',args.worlds,use_graph=args.mode=='graph')
setup=time.perf_counter()-start_setup
seconds=[];hashes=[];deltas=[];first=None
for trial in range(args.trials):
    print(json.dumps({'worlds':args.worlds,'trial':trial,'stage':'reset'}),flush=True)
    env.reset_selected(np.ones(args.worlds,dtype=bool))
    env.qpos.copy_(env.home.expand_as(env.qpos));env.qvel.zero_();env.ctrl.copy_(env.home_ctrl.expand_as(env.ctrl))
    torch.musa.synchronize()
    with ax.ScopedDevice('musa:0'):
        # After capture, keep replaying the graph. Direct step() can replace
        # the vendor's global scratch buffers referenced by the captured graph.
        for _ in range(16):
            if env.graph is None:mjw.step(env.m,env.d)
            else:ax.capture_launch(env.graph)
    ax.synchronize()
    start=time.perf_counter()
    with ax.ScopedDevice('musa:0'):
        for _ in range(args.steps):
            if env.graph is None:mjw.step(env.m,env.d)
            else:ax.capture_launch(env.graph)
    ax.synchronize()
    seconds.append(time.perf_counter()-start)
    qpos=env.qpos.cpu().numpy().copy()
    assert np.isfinite(qpos).all()
    if first is None:first=qpos.copy()
    deltas.append(float(np.max(np.abs(qpos-first))))
    hashes.append(hashlib.sha256(qpos.tobytes()).hexdigest())
    print(json.dumps({'worlds':args.worlds,'mode':args.mode,'trial':trial,'seconds':seconds[-1],'repeat_qpos_max_difference':deltas[-1]}),flush=True)
row={'backend':'native MUSA '+args.mode,'worlds':args.worlds,'seconds':seconds,
     'setup_seconds':setup,'median_physics_steps_per_second':args.worlds*args.steps/statistics.median(seconds),
     'all_worlds_finite':True,'contact_capacity':env.d.naconmax,'state_device':str(env.d.qpos.device),
     'lifecycle':'Independent process; NativeMusaVecEnv owns contexts, graph and reset; Torch copies outside AX scopes',
     'trial_qpos_sha256':hashes,'repeat_qpos_max_differences':deltas,'steps_per_trial':args.steps,'trials':args.trials}
np.savez_compressed(out.with_suffix('.npz'),qpos=qpos)
out.write_text(json.dumps(row,indent=2));print(json.dumps(row),flush=True)
env.close()
```

</details>

## scripts/render_walking_run.py

SHA256：`9683c4cdd992f81ab1249d9c4f7dd3f9979b7745dfe74cf863c90f1a4953f9dd`

<details>
<summary>展开完整源码</summary>

```python
"""Render retained physics states without integrating a new trajectory."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from g1_scratch_recipe import load_task_model
from g1_locomotion_train import render_trajectory

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True)
    p.add_argument('--label',choices=['before','after','reloaded'],required=True)
    a=p.parse_args();run=ROOT/a.run
    assert not (run/f'{a.label}.mp4').exists(),'Preserve existing videos; select an unrendered trajectory'
    result=json.loads((run/'result.json').read_text())
    model,_=load_task_model(result['recipe'])
    render_trajectory(SimpleNamespace(model=model),run,a.label)
    print('Rendered retained states:',run.name,a.label,'physics source:',result.get('physics','native MUSA evaluation'))

if __name__=='__main__':main()
```

</details>

## scripts/report.py

SHA256：`62b8e19abcaac54e4841978a61b586f24db99acae6b67351f9d426e19e1dcf50`

<details>
<summary>展开完整源码</summary>

````python
"""Generate the reproducibility article from measured result files."""
import csv
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs';DOC.mkdir(exist_ok=True)
FIG=ROOT/'artifacts/figures';FIG.mkdir(exist_ok=True)

def read(relative):
    path=ROOT/relative
    return json.loads(path.read_text()) if path.is_file() else {}

names=['pendulum-native-seed42-r3','pendulum-native-seed43-host-r2','g1-native-seed42-r2']
runs={name:read(f'artifacts/{name}/result.json') for name in names}
training_rows=[]
curves=[]
for name,result in runs.items():
    path=ROOT/f'artifacts/{name}/metrics.jsonl'
    rows=[json.loads(line) for line in path.read_text().splitlines() if line] if path.exists() else []
    curves.append((name,rows))
    training_rows.extend({'run':name,'steps':r['steps'],'mean_episode_length':r['mean_episode_length'],
                          'mean_episode_return':r['mean_episode_return'],'elapsed_seconds':r['elapsed_seconds']} for r in rows)
if training_rows:
    with (FIG/'training-curves.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=training_rows[0].keys());writer.writeheader();writer.writerows(training_rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4),dpi=160)
    for name,rows in curves:
        ax=axes[1] if name.startswith('g1') else axes[0]
        ax.plot([r['steps'] for r in rows],[r['mean_episode_length'] for r in rows],label=name.replace('-native','')+(' (interrupted)' if (ROOT/f'artifacts/{name}/interrupted.txt').exists() else ''))
    for ax,title in zip(axes,['Balance task | native MUSA physics + PPO','Unitree G1 | PPO experiment']):
        ax.set_title(title);ax.set_xlabel('Training transitions');ax.set_ylabel('Mean episode length');ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.suptitle('GPUFree / MTT S4000 / real training from random weights',fontsize=13)
    fig.tight_layout();fig.savefig(FIG/'native-training-curves.png');plt.close(fig)

def avg(values):return f'{statistics.mean(values):.1f}' if values else '尚无最终评估'
table=[]
for name,result in runs.items():
    if not result:
        interrupted=(ROOT/f'artifacts/{name}/interrupted.txt').exists()
        status='中断，保留原始曲线' if interrupted else '正在运行'
        table.append(f'| {name} | {status} | — | — | — |')
    else:
        table.append(f"| {name} | {result['timesteps']:,} | {avg(result['baseline_lengths'])} | {avg(result['trained_lengths'])} | {result['optimization_epochs']} / {result['adam_step_counters']} |")
benchmark=read('artifacts/g1-throughput-recorded/result.json')
bench_rows=benchmark.get('rows',[])
bench_table='\n'.join(f"| {r['backend']} | {r['worlds']} | {r.get('cpu_threads','—')} | {r['median_physics_steps_per_second']:,.0f} |" for r in bench_rows) or '| 等待无并发训练时测量 | — | — | — |'
if bench_rows:
    with (FIG/'physics-throughput.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['backend','worlds','cpu_threads','median_physics_steps_per_second'])
        for r in bench_rows:writer.writerow([r['backend'],r['worlds'],r.get('cpu_threads'),r['median_physics_steps_per_second']])

article=f'''# 在 GPUFree 浏览器里训练机器人：MTT S4000、宇树 G1 与 MUSA 实机复现

GPUFree 的浏览器入口已经可以承载国产 GPU 机器人实验：在同一个 S4000 Pod 中，宇树 G1 的接触物理、状态张量和 PPO 策略运行在 MUSA 上，CPU Mesa 负责把轨迹渲染成浏览器画面。我们从随机权重开始训练，保留代码、优化器、曲线与评估；其中 G1 的训练通路已打通，稳定行走仍未验收。

这篇记录对应 2026-11-28 的真实 GPUFree Pod。它也纠正了第一阶段的判断：原仓库入口为空，不能推出没有 MUSA 源码。继续搜索官方组织后，找到了可编译的原生实现，并完成 SDK 5.2.0 上的实际运行。

## 1. 先确认 Pod，而不是假设 CUDA 兼容

| 项目 | 本次实测 |
|---|---|
| GPU | MTT S4000，48 GiB，mp_22 |
| 驱动 / SDK / 固件 | 5.2.0-server / 5.2.0 / MTBios 3.4.8 |
| 系统 | Ubuntu 22.04 x86_64；Python 3.10.12；GCC 11.4 |
| Torch | 2.11.0.post1；torch_musa 运行时 2.11.0.post1+b431668 |
| 新增依赖 | MuJoCo 3.4.0、NumPy 1.26.4、SB3 2.7.0、Gymnasium 1.2.1、CMake 3.31.6 |
| 容器配额 | 30 CPU、100 GiB 内存；可访问分配的 MUSA/DRM 设备 |
| 图形 | CPU Mesa llvmpipe；未验证 S4000 图形渲染 |

复用了 GPUFree 现有镜像里的 Torch/MUSA SDK、SSH、Jupyter 和文件访问入口。实验写入独立数据盘目录，不更换驱动，不修改生产集群，不覆盖第一阶段数据。原镜像的 EGL 库存在零字节文件，因此将固定 Ubuntu Mesa 包解到私有目录，通过局部库路径启用 OSMesa。`sysdeps/debs` 和依赖锁随包保存。

设备、权限、固件和依赖证据见 `artifacts/preflight-native.json`、`artifacts/python-packages.json`。Python 调度、NumPy 接口与视频编码仍在 CPU 上；“GPU 物理与 GPU 策略”不表示整个流程没有 CPU 工作。

## 2. 找到真正可用的官方源码

| 官方仓库 | 本次锁定的提交 | 用途 |
|---|---|---|
| [mujoco_warp_musa_c](https://github.com/MooreThreads/mujoco_warp_musa_c) | ff587abf71f3f93adfd293003a9d42268ca2a40c | Python 接口与 MuJoCo 适配 |
| [mujoco_musa](https://github.com/MooreThreads/mujoco_musa) | dcf16eb7bd0783af070e09168ed2b0f6c5deb009 | C++ / MUSA 物理内核 |
| [axInfrastructure](https://github.com/MooreThreads/axInfrastructure) | 9f838fe4e894335068f5883ed00f2fac4bfff046 | 设备数组、流、图与 DLPack |

子模块按父仓库引用的提交下载，所有归档 SHA256 位于 `artifacts/source-download.json`。上游 README 声明 S4000/S5000 与 SDK 4.3.4；包元数据约束 Python 3.10、MuJoCo 3.4.0、axinfra 0.0.4。本次 SDK 是 5.2.0，因此通过真实编译与测试确认这一组合，而不是将文档支持范围直接外推。

G1 来自 [MuJoCo Menagerie 官方模型](https://github.com/google-deepmind/mujoco_menagerie/tree/79a68d43c43bf2a2b281495be4c0fe7759506db2/unitree_g1)，固定提交 `79a68d43c43bf2a2b281495be4c0fe7759506db2`。使用 `scene_mjx.xml`，nq=36、nv=35、29 个控制量。64 个模型与许可证文件逐一校验，详见 `packaging/model.lock.json`。

## 3. 从源码构建，到真实 G1 接触仿真

`scripts/build_vendor.sh` 建立继承厂商 Torch 的独立环境，编译 axInfrastructure 和 MuJoCo MUSA 共享库。构建并行度限制为 12；axInfra 目标 mp_22，原生物理库按上游配置编译 mp_22/mp_31。

```bash
bash scripts/build_vendor.sh
source scripts/env.sh
python scripts/verify_model.py
python scripts/native_smoke.py --scene g1 --worlds 8 --steps 128 --out artifacts/my-g1-check
```

本次 1 世界、256 步 G1 实验覆盖 1.024 秒模拟时间，产生真实接触，状态均为有限值。第一步相对 CPU MuJoCo 的 qpos 最大绝对误差约 `8.27e-8`，qvel 约 `2.13e-5`；256 步后 qpos 最大差约 `6.97e-5`。8 世界、128 步检查也通过。容差明确保存在结果中，不能把某个轨迹的吻合当成所有碰撞场景都正确。

`d.qpos`、`d.qvel`、`d.ctrl` 是原生 MUSA 数组。通过 DLPack 建立 Torch 视图，并验证设备为 `musa:0`、底层指针相等。浏览器视频使用 GPU 积分产生的 qpos；CPU 调用 `mj_forward` 准备渲染状态，其中也会进行前向计算；训练轨迹的积分没有交给 CPU `mj_step`。

厂商 MUSA 测试集（all_tests）的原始、缓存修复、可选提前结束版本均运行 779 项：776 项通过、2 项盒体边碰撞失败、1 项跳过。候选对与几何传输正确，两项失败发生在完整窄相路径，尚未修好。诊断代码与原日志全部保留，见 [失败记录](failures.md)。本次没有通过放宽容差或屏蔽失败来宣布兼容。

## 4. 原生物理和策略一起训练：实际学到了什么

采用原生 MUSA VecEnv 接入 SB3 PPO。物理在 MUSA 内核中推进；控制、观测、奖励使用 Torch 张量，SB3 NumPy 接口仍有设备传输。新运行另外审计 CPU `mj_step` 调用数，保存参数与梯度设备、优化器步数、训练前后权重哈希和代码快照。

| 实验目录 | 真实采样 | 训练前平均回合长度 | 训练后平均回合长度 | 优化轮次 / Adam 步数 |
|---|---:|---:|---:|---|
{chr(10).join(table)}

固定评估种子为 20261128，10 个回合、上限各 1000 步。视频另用种子 777，画面标签标明训练前后。倒立摆是验证“物理—采样—优化—评估—可视化”的最小任务；它不是 G1 行走能力的替代证明。

![GPUFree 原生 MUSA 训练曲线](../artifacts/figures/native-training-curves.png)

G1 是简化的速度跟踪任务：home 姿态加位置动作，加入前向速度、直立、动作与关节速度代价，跌倒终止。它没有成熟步态训练配方、课程或域随机化。本次 G1 的评估回合长度从 61.8 增至约 70.1 步，但平均回报反而从约 50.2 降至约 29.5，仍然跌倒，没有学会有效行走。

另做了扰动姿态与非零控制对照：64 步 G1 轨迹相对 CPU 的 qpos 最大偏差约 0.00407，说明短程第一步数值对照不能作为长时间轨迹一致性的保证。所有差异序列与原始状态随包保留。

直接调用版本在 86016 次采样后中断，保留为失败现场，没有最终评估。构建重跑原地覆盖实验共享库是操作失误，已改为原子替换；受影响运行不计作成功实验。新的完整参考实验重新从随机权重开始。旧直接调用版本使用补丁前已加载的缓存代码，环境随机数顺序由评估与视频重置延续；后续可选收敛检查版本明确重设训练环境种子。因此两者不是仅改变执行方式的公平速度或学习效果对比。早期 G1 与未完成对照运行期间有验证任务并发，其墙钟仅作过程记录；新的倒立摆参考运行按串行流程执行，学习阶段约 218.01 秒，不含前后评估和视频。以上均不能作为硬件加速倍率。

## 5. 图执行与并行吞吐：测量范围要说清楚

三处补丁均未修改原生物理内核：流析构增加所属上下文保护；临时数组缓存统一标量数据类型，避免每次调用重新分配。第二处补丁使单步图捕获可用。G1 与倒立摆都从相同初始状态对照直接调用和图执行，结果在约定容差内一致。Torch 外部流捕获在本环境报错，因此使用 axInfra 自有流，跨框架显式同步。

倒立摆默认求解器有 100 次迭代，图执行长训练观测到过高开销，因此保留日志后中断。另提供可选的 CPU 收敛检查调度：仅在所有原生 done 标记为真后结束迭代，不改物理方程、求解容差或最大迭代数。带非零控制和关节限位的倒立摆 64 步对照中，两种调度 qpos 完全相同；相对 CPU 的最终 qpos 最大误差约 2.79e-7。完整回归仍为相同的两项失败。G1 的这项严格对照差异约 5.01e-4，未达 5e-5 标准，因此训练接口对 G1 禁用该选项。该检查的失败现场和原始数组也保留。

下表为 G1 固定 home 控制下的**纯物理步**，不包含策略、奖励、观测复制、训练重置或渲染。每组 16 步预热、256 步测量、5 次重复测量，取中位数。机器人可以倒下，不能把它宣传成正常行走环境的端到端训练吞吐。CPU 与 GPU 采用同一 MuJoCo 3.4.0 模型配置（CPU 为 float64，MUSA 为 float32）；测量时不并发训练。

| 后端 | 并行世界 | CPU 线程 | 中位物理步 / 秒 |
|---|---:|---:|---:|
{bench_table}

CPU 与直接 MUSA 的全部六档测量已完成；图模式只完成 1 与 8 世界，32 世界及以上的压力路径未通过，多次复测出现运行时、固件和释放错误。它们没有填入吞吐数字。新的进程基础计算和 8 步直接 G1 数值复核均通过，但不能据此宣布图压力路径已修好。默认复现基准只执行已通过的直接模式，诊断脚本和所有失败版本保留。

本次覆盖批量内，原生 MUSA 吞吐未超过 CPU 线程基准。这个软件栈尚不能用于宣称 G1 物理加速优势，也不能从本次结果推断硬件上限。

原始试验时长、图准备耗时、最终状态与接触数位于 `artifacts/g1-throughput-recorded/`。CSV 位于 `artifacts/figures/`，可自行重新画图。

## 6. 在 GPUFree 浏览器里复现

将交付包解到 Pod 的独立数据盘目录，执行构建脚本，然后在 JupyterLab 打开 `Browser_Lab.ipynb`，选择“运行所有单元格”。默认 quick 模式执行短训练以验证路径；将 MODE 改为 full 可重新跑 131072 次采样。新的目录名包含时间戳，不覆盖参考权重或旧实验。

```bash
source scripts/env.sh
python scripts/native_train.py --task g1 --worlds 32 --steps 131072 --seed 42 --out artifacts/my-g1-training
python scripts/native_train.py --task pendulum --worlds 16 --steps 131072 --seed 43 --host-early-stop --out artifacts/my-balance-training
python scripts/dashboard.py
```

浏览器看板是 `web/index.html`，由现有 Jupyter `/files/` 路由提供，无需增加外部端口。视频嵌入页面，适配 Jupyter HTML 的安全隔离；不关闭认证或放宽安全策略。看板展示真实曲线与视频，TensorBoard 原始事件也保留。

`packaging/Dockerfile.experimental` 给出复用 GPUFree 现有镜像的封装方式：构建时编译依赖，运行时将实验输出放在数据卷，保留原来的 Jupyter/SSH 启动逻辑。目前尚未拿到并锁定基础镜像 registry digest，也没有完成镜像构建及新建 Pod 冷启动验收。因此当前交付是已在现有 Pod 验证的完整实验包；“用户创建 Pod 即可体验”仍需要最后的镜像验收。

## 证据与再次运行

- 官方源码与固定模型：`packaging/*lock*`、`artifacts/source-download.json`、`artifacts/model-manifest.json`。
- 构建与补丁：`artifacts/build-vendor.log`、`artifacts/built-libraries.sha256`、`packaging/patches/`。
- CPU 数值对照：`artifacts/g1-native-smoke/`、`artifacts/g1-native-worlds8/` 与相应原始日志；具体目录见证据索引。
- 训练：每轮目录包含权重、metrics.jsonl、baseline/result JSON、TensorBoard、视频和 NPZ 轨迹；新运行还含代码与参数快照。
- 测试与失败：`artifacts/vendor-tests*.log`、`docs/failures.md`。图验证与碰撞诊断也可独立运行。
- 包校验：交付归档的 SHA256 与逐文件清单随包提供。第一阶段归档保持不变，本文结论以第二阶段的真实原生 MUSA 实验为准。
'''
(DOC/'article.md').write_text(article)
print('Generated GPUFree native MUSA article and measured CSV/figure outputs')
````

</details>

## scripts/run_g1_scratch.py

SHA256：`6849f823cd0e0e8965625f57f1f8f5af1a4c5f9cc98b3aa0860baa4873b286b1`

<details>
<summary>展开完整源码</summary>

```python
"""Reproduce the random-init curriculum; no external policy is downloaded."""
import argparse
import datetime
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['full','quick'],default='full')
    p.add_argument('--prefix',default='g1-scratch-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    a=p.parse_args();assert re.fullmatch(r'[a-zA-Z0-9_-]+',a.prefix)
    (ROOT/'artifacts').resolve().mkdir(parents=True,exist_ok=True)
    directory=ROOT/'artifacts'/f'{a.prefix}-pipeline';directory.mkdir(exist_ok=False)
    shutil.copy2(__file__,directory/'runner.py')
    status={'mode':a.mode,'goal':'Random weights to 10 seconds of walking; no pretrained actor',
            'commands':[],'complete':False,'walking_accepted':False}
    def run(script,*args):
        command=[sys.executable,str(ROOT/'scripts'/script),*map(str,args)]
        status['commands'].append({'script':script,'args':list(map(str,args)),'exit_code':None})
        (directory/'pipeline.json').write_text(json.dumps(status,indent=2))
        print('GPUFree stage:',script,*map(str,args),flush=True)
        result=subprocess.run(command,cwd=ROOT)
        status['commands'][-1]['exit_code']=result.returncode
        (directory/'pipeline.json').write_text(json.dumps(status,indent=2))
        result.check_returncode()
    run('doctor.py','--out',str(directory.relative_to(ROOT)/'preflight.json'))
    run('verify_model.py')
    base=['--mode','scratch','--optimizer','foreach','--defer-render']
    pilot=f'artifacts/{a.prefix}-pilot';standing=f'artifacts/{a.prefix}-v1'
    gait=f'artifacts/{a.prefix}-v3';native=f'artifacts/{a.prefix}-native-training'
    evaluation=f'artifacts/{a.prefix}-native-evaluation'
    run('g1_locomotion_train.py',*base,'--physics','cpu','--recipe','legged12-v1','--worlds',128,
        '--steps',32768 if a.mode=='full' else 16384,'--seed',125,'--out',pilot)
    if a.mode=='full':
        run('g1_locomotion_train.py',*base,'--physics','cpu','--recipe','legged12-v1','--worlds',256,
            '--rollout-steps',64,'--batch-size',1024,'--epochs',5,'--steps',4194304,'--seed',125,
            '--resume',pilot+'/policy.zip','--out',standing)
        run('g1_locomotion_train.py',*base,'--physics','cpu','--recipe','legged12-v3','--worlds',256,
            '--rollout-steps',64,'--batch-size',1024,'--epochs',5,'--steps',8388608,'--seed',127,
            '--entropy-coef',.01,'--reset-log-std',-.9,'--resume',standing+'/policy.zip','--out',gait)
    else:gait=pilot
    run('g1_locomotion_train.py',*base,'--physics','musa','--recipe','legged12-v3' if a.mode=='full' else 'legged12-v1',
        '--worlds',128 if a.mode=='full' else 8,'--rollout-steps',64,'--batch-size',512,'--epochs',5,
        '--steps',65536 if a.mode=='full' else 1024,'--seed',129,'--learning-rate',.0001,
        '--entropy-coef',.001,'--reset-log-std',-1.5,'--resume',gait+'/policy.zip','--out',native)
    run('verify_scratch_lineage.py','--training',native)
    run('g1_locomotion_evaluate.py','--policy',native+'/policy.zip','--seed',20261204,'--out',evaluation)
    result=json.loads((ROOT/evaluation/'result.json').read_text())
    if result['walking_10s_episodes_passed']==10:
        run('verify_walking_evidence.py','--run',evaluation,'--training',native)
        status['walking_accepted']=True
    else:print('This run did not meet walking acceptance. All trajectories and failures are retained.',flush=True)
    run('render_walking_run.py','--run',pilot,'--label','before')
    run('g1_walking_dashboard.py','--run',native,'--evaluation',evaluation,'--initial',pilot)
    status.update(complete=True,training_run=native,evaluation_run=evaluation,dashboard='web/'+Path(native).name+'.html')
    (directory/'pipeline.json').write_text(json.dumps(status,indent=2))
    print(json.dumps(status,indent=2))

if __name__=='__main__':main()
```

</details>

## scripts/setup_mesa.sh

SHA256：`a4b05da375751c3f9b399b0974e30d05f0fb62bf36d74cbcd670bf2fabc3d832`

<details>
<summary>展开完整源码</summary>

```bash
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
```

</details>

## scripts/snapshot_policy.py

SHA256：`c3fa9abe442036bf43827b05a305937e9e723d31b92463a2152aac1fdc5dcff6`

<details>
<summary>展开完整源码</summary>

```python
"""Freeze a complete checkpoint while training continues, validating ZIP CRC."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    run=ROOT/a.run;out=ROOT/a.out;out.mkdir(parents=True,exist_ok=False)
    src=run/'latest-policy.zip';temporary=out/'policy.tmp'
    for attempt in range(40):
        try:
            before=src.stat();shutil.copyfile(src,temporary)
            with zipfile.ZipFile(temporary) as archive:
                assert archive.testzip() is None
                assert {'data','policy.pth','policy.optimizer.pth'}.issubset(archive.namelist())
                metadata=json.loads(archive.read('data'))
            after=src.stat()
            assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
            temporary.replace(out/'policy.zip');break
        except (OSError,zipfile.BadZipFile,AssertionError):
            if attempt==39:raise
            time.sleep(.1)
    for name in ('arguments.json','recipe.json','algorithm.json','upstream.lock.json','native-source.lock.json'):
        path=run/name
        if path.exists():shutil.copy2(path,out/name)
    report={'source_run':str(run.relative_to(ROOT)),'source_file':'latest-policy.zip',
            'saved_num_timesteps':metadata.get('num_timesteps'),'zip_crc_valid':True,
            'sha256':hashlib.sha256((out/'policy.zip').read_bytes()).hexdigest()}
    (out/'snapshot.json').write_text(json.dumps(report,indent=2));shutil.copy2(__file__,out/'snapshot-code.py')
    print(json.dumps(report),flush=True)

if __name__=='__main__':main()
```

</details>

## scripts/summarize_numeric.py

SHA256：`83f5c33b0d24958e93053f8fbd9bde68e0799e5f3427bced59cc6d236cd3e50e`

<details>
<summary>展开完整源码</summary>

```python
import json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
rows=[]
for scene in ('pendulum','g1'):
 z=np.load(root/f'artifacts/nonzero-control-{scene}.npz')
 delta=np.abs(z['native_qpos']-z['early_qpos'])
 errors=np.max(np.abs(z['native_qpos']-z['cpu_qpos']),axis=1)
 rows.append({'scene':scene,'steps':len(errors),'nonzero_controls':True,'first_qpos_error':float(errors[0]),'max_cpu_native_qpos_error':float(errors.max()),'final_cpu_native_qpos_error':float(errors[-1]),'host_exit_max_qpos_difference':float(delta.max()),'host_exit_allclose_at_5e_5':bool(delta.max()<5e-5),'host_exit_enabled_in_training':scene=='pendulum','source_npz':f'nonzero-control-{scene}.npz'})
(root/'artifacts/nonzero-control-summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2))
```

</details>

## scripts/verify_model.py

SHA256：`2e89cfacaa2c29bcd0d4f13c73292333127d0f3933ad3bace56a3c455f85768d`

<details>
<summary>展开完整源码</summary>

```python
#!/usr/bin/env python3
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
lock = json.loads((root / "packaging/model.lock.json").read_text())
for item in lock["files"]:
    path = root / "reference/sources/menagerie" / item["path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], str(path)
(root / "artifacts").mkdir(parents=True, exist_ok=True)
(root / "artifacts/model-manifest.json").write_text(json.dumps(lock, indent=2))
print(f"Verified {len(lock['files'])} official model files at {lock['revision']}")
```

</details>

## scripts/verify_results.py

SHA256：`ef1ae8b669d29210d5ce1ef6e14abd7fa37a8ddc20fcdc8b4b64883a11c24189`

<details>
<summary>展开完整源码</summary>

```python
"""Verify saved runtime evidence without re-training or hiding known failures."""
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile
import torch
import torch_musa

root=Path(__file__).resolve().parents[1]
rows=[]
for name in ('g1-native-seed42-r2','pendulum-native-seed43-host-r2'):
    folder=root/'artifacts'/name
    result=json.loads((folder/'result.json').read_text())
    assert result['timesteps']==131072 and result['parameters_changed']
    assert result['parameter_devices']==['musa:0'] and result['gradient_devices']==['musa:0']
    assert result['audited_cpu_mj_step_calls']==0 and not result['pretrained_weights']
    assert result['adam_step_counters']==[5120]
    with zipfile.ZipFile(folder/'policy.zip') as package:
        blob=package.read('policy.pth')
        tensors=torch.load(io.BytesIO(blob),map_location='cpu',weights_only=True)
    digest=hashlib.sha256(b''.join(value.contiguous().numpy().tobytes() for value in tensors.values())).hexdigest()
    assert digest==result['after_sha256'],name
    row={'run':name,'timesteps':result['timesteps'],'saved_weight_hash_matches_report':True,
         'policy_tensors':len(tensors),'tensor_elements':sum(t.numel() for t in tensors.values()),
         'saved_musa_location_tag_present':b'musa:0' in blob,
         'baseline_mean_length':sum(result['baseline_lengths'])/10,
         'trained_mean_length':sum(result['trained_lengths'])/10,
         'evaluation_episodes_reaching_limit':sum(length==1000 for length in result['trained_lengths']),
         'cpu_mj_step_calls':0,'g1_walking_learned':result.get('g1_walking_learned')}
    rows.append(row)
    for filename in ('before.mp4','after.mp4','before-trajectory.npz','after-trajectory.npz','metrics.jsonl'):
        assert (folder/filename).stat().st_size>0

notebook=json.loads((root/'Browser_Lab.executed.ipynb').read_text())
cells=[c for c in notebook['cells'] if c['cell_type']=='code']
assert all(c.get('execution_count') is not None for c in cells)
assert not any(o.get('output_type')=='error' for c in cells for o in c.get('outputs',[]))
model=json.loads((root/'packaging/model.lock.json').read_text())
for item in model['files']:
    file=root/'reference/sources/menagerie'/item['path']
    assert hashlib.sha256(file.read_bytes()).hexdigest()==item['sha256']

tests=(root/'artifacts/vendor-tests-final.log').read_text()
count=int(re.search(r'Ran (\d+) tests',tests).group(1))
assert count==779 and 'FAILED (failures=2, skipped=1)' in tests
failures=re.findall(r'^FAIL: (.+)$',tests,re.M)
assert len(failures)==2 and 'box_box_ee' in failures[0] and 'box_box_ee_deep' in failures[1]
benchmark=json.loads((root/'artifacts/g1-throughput-recorded/result.json').read_text())
assert benchmark['trials']==5 and all(r['all_worlds_finite'] for r in benchmark['rows'])
libraries=[]
for line in (root/'artifacts/built-libraries.sha256').read_text().splitlines():
    digest,path=line.split(maxsplit=1);file=Path(path)
    assert hashlib.sha256(file.read_bytes()).hexdigest()==digest
    libraries.append({'file':str(file.relative_to(root)),'sha256':digest})

prefix=[]
for name in ('pendulum-native-seed43-host','pendulum-native-seed43-host-r2'):
    prefix.append({r['steps']:r for r in map(json.loads,(root/f'artifacts/{name}/metrics.jsonl').read_text().splitlines())})
common=sorted(set(prefix[0])&set(prefix[1]))
fields=('mean_episode_return','mean_episode_length','optimization_epochs','train/entropy_loss','train/value_loss')
difference=max(abs(float(prefix[0][step][field])-float(prefix[1][step][field])) for step in common for field in fields if field in prefix[0][step])
report={'delivery_status':'verified experiment with partial backend compatibility',
        'training':rows,'notebook_code_cells_passed':len(cells),'official_model_files_verified':len(model['files']),
        'upstream_tests':{'scope':'Vendor MUSA all_tests suite','ran':count,'failures':2,'skipped':1,'passed':776,'known_failure_names':failures,'test_process_exit_code':1},
        'benchmark_rows':len(benchmark['rows']),'graph_stress_accepted':benchmark['graph_stress_accepted'],'binary_libraries':libraries,
        'repeated_training_prefix':{'previous_run_interrupted':True,'compared_rollouts':len(common),'through_step':max(common),'fields':fields,'max_abs_difference':difference},
        'fresh_pod_image_accepted':False,'gpu_graphics_rendering_accepted':False}
(root/'artifacts/delivery-verification.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
```

</details>

## scripts/verify_scratch_lineage.py

SHA256：`79b148e1b672d4f6957a49513712fae01b3ebbe2d93cbd192773f2ab5978ff03`

<details>
<summary>展开完整源码</summary>

```python
"""Verify every own-checkpoint link back to a reproducible random initialization."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import torch_musa
from gymnasium import Env, spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from g1_locomotion_train import digest

ROOT = Path(__file__).resolve().parents[1]

class ShapeOnlyEnv(Env):
    """No simulation, teacher, model asset, or saved weights are read here."""
    def __init__(self, observations, actions):
        self.observation_space = spaces.Box(-np.inf, np.inf, (observations,), np.float32)
        self.action_space = spaces.Box(-1, 1, (actions,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(self.observation_space.shape, np.float32), {}

    def step(self, action):
        return np.zeros(self.observation_space.shape, np.float32), 0., False, False, {}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--training', required=True)
    a = parser.parse_args()
    final = ROOT / a.training
    run = final
    chain = []
    seen = set()
    torch.set_num_threads(1)
    while True:
        assert run.resolve().is_relative_to(ROOT.resolve())
        assert run not in seen, 'Checkpoint lineage must be acyclic'
        seen.add(run)
        args = json.loads((run / 'arguments.json').read_text())
        result = json.loads((run / 'result.json').read_text())
        assert args['mode'] == result['mode'] == 'scratch'
        assert result['pretrained_weights'] is False and result['pretrained_actor_loaded'] is False
        assert result['reference_actor_sha256'] is None
        assert result['parameters_changed'] and result['before_sha256'] != result['after_sha256']
        assert result['policy_devices'] == result['gradient_devices'] == ['musa:0']
        policy = PPO.load(run / 'policy.zip', device='musa')
        assert digest(policy.policy) == result['after_sha256']
        row = {'run': str(run.relative_to(ROOT)), 'seed': args['seed'],
               'transitions_this_run': result['training_transitions_this_run'],
               'cumulative_transitions': result['timesteps'],
               'initial_state_sha256': result['before_sha256'],
               'final_state_sha256': result['after_sha256'],
               'policy_file_sha256': hashlib.sha256((run / 'policy.zip').read_bytes()).hexdigest(),
               'code_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted((run / 'code').glob('*.py'))}}
        chain.append(row)
        if not args.get('resume'):
            shape_env = DummyVecEnv([lambda: ShapeOnlyEnv(policy.observation_space.shape[0], policy.action_space.shape[0])])
            # These are the actual scratch factory's network and initialization settings.
            fresh = PPO('MlpPolicy', shape_env, device='musa', seed=args['seed'],
                        policy_kwargs={'net_arch': dict(pi=[128, 128], vf=[128, 128]),
                                       'log_std_init': -1, 'optimizer_kwargs': {'eps': 1e-5}},
                        verbose=0)
            assert digest(fresh.policy) == result['before_sha256'], 'Recorded root must match a fresh seeded network'
            row['random_initialization_reproduced_without_saved_weights'] = True
            shape_env.close()
            break
        parent = ROOT / args['resume']
        assert hashlib.sha256(parent.read_bytes()).hexdigest() == result['resume_checkpoint_file_sha256']
        parent_result = json.loads((parent.parent / 'result.json').read_text())
        assert parent_result['after_sha256'] == result.get('resume_loaded_state_sha256',result['before_sha256'])
        if args.get('reset_log_std') is not None:
            parent_policy = PPO.load(parent, device='musa')
            with torch.no_grad():parent_policy.policy.log_std.fill_(args['reset_log_std'])
            assert digest(parent_policy.policy) == result['before_sha256']
            row['exploration_log_std_reset'] = args['reset_log_std']
        else:assert parent_result['after_sha256'] == result['before_sha256']
        assert parent_result['timesteps'] + result['training_transitions_this_run'] == result['timesteps']
        run = parent.parent
    report = {'from_random_weights_lineage_verified': True,
              'root_to_final': list(reversed(chain)),
              'total_transitions': sum(r['transitions_this_run'] for r in chain),
              'pretrained_actor_or_teacher_loaded': False}
    assert report['total_transitions'] == chain[0]['cumulative_transitions']
    (final / 'scratch-lineage-verification.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
```

</details>

## scripts/verify_walking_evidence.py

SHA256：`f7083511073730d386f64b2fb740d320bf85c85c982bcc36cb0b2c4b705c727f`

<details>
<summary>展开完整源码</summary>

```python
"""Recompute acceptance from all ten raw trajectories, independently of reward."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--training',required=True)
    a=p.parse_args();run=ROOT/a.run;training=ROOT/a.training
    result=json.loads((run/'result.json').read_text());learned=json.loads((training/'result.json').read_text())
    trace=np.load(run/'reloaded-all-trajectories.npz')
    q=trace['qpos'];v=trace['qvel'];feet=trace['foot_positions'];done=trace['done']
    assert q.shape==(500,10,36) and v.shape==(500,10,35)
    assert np.isfinite(q).all() and np.isfinite(v).all()
    np.testing.assert_allclose(np.linalg.norm(q[:,:,3:7],axis=2),1,rtol=0,atol=1e-4)
    assert (np.linalg.norm(np.diff(q[:,:,:3],axis=0),axis=2)<.15).all(),'Root position must be continuous'
    assert abs(float(trace['control_dt'])-.02)<1e-12
    assert not done[:-1].any() and done[-1].all()
    up=1-2*(q[:,:,4]**2+q[:,:,5]**2)
    assert (q[:,:,2]>.45).all() and (q[:,:,2]<1.3).all() and (up>.7).all()
    differences=feet[:,:,0,2]-feet[:,:,1,2];counts=[]
    for i in range(10):
        signs=np.where(differences[:,i]>.015,1,np.where(differences[:,i]<-.015,-1,0))
        nonzero=signs[signs!=0];count=int(np.count_nonzero(nonzero[1:]!=nonzero[:-1]));counts.append(count)
        assert count>=6
        assert abs(float(q[-1,i,0])-result['episodes'][i]['forward_distance_m'])<1e-5
        assert count==result['episodes'][i]['foot_alternations']
    assert (q[-1,:,0]>=1).all()
    assert result['cpu_mj_step_calls']==0
    if learned['state_device']=='cpu':assert learned['cpu_mj_step_calls']>0 and 'CPU' in learned['physics']
    else:assert learned['cpu_mj_step_calls']==0 and learned['state_device']=='musa:0'
    assert result['external_force_max_abs']==0 and result['root_joint_type']==0
    np.testing.assert_allclose(result['gravity'],[0,0,-9.81],rtol=0,atol=1e-12)
    import torch
    with zipfile.ZipFile(training/'policy.zip') as archive:
        raw=archive.read('policy.pth');state=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
    digest=hashlib.sha256(b''.join(v.contiguous().numpy().tobytes() for v in state.values())).hexdigest()
    assert digest==learned['after_sha256']==result['saved_policy_state_sha256']
    assert learned['before_sha256']!=learned['after_sha256'] and learned['parameters_changed']
    assert learned['gradient_devices']==['musa:0'] and learned['policy_devices']==['musa:0']
    scratch=not learned['pretrained_weights'] and learned['mode']=='scratch'
    if scratch:
        np.testing.assert_allclose(trace['physics_time'],np.broadcast_to((np.arange(500)+1)[:,None]*.02,(500,10)),rtol=0,atol=.0005)
        lineage=json.loads((training/'scratch-lineage-verification.json').read_text())
        assert lineage['from_random_weights_lineage_verified'] and not lineage['pretrained_actor_or_teacher_loaded']
        assert lineage['total_transitions']==learned['timesteps']
        assert lineage['root_to_final'][-1]['final_state_sha256']==digest
    report={'raw_trajectory_acceptance_recomputed':True,'episodes_passed':10,'continuous_seconds':10,
            'forward_distance_range_m':[float(q[-1,:,0].min()),float(q[-1,:,0].max())],
            'minimum_height_m':float(q[:,:,2].min()),'minimum_upright':float(up.min()),
            'foot_alternations':counts,'saved_weight_hash_matches_training_and_reloaded_policy':True,
            'policy_state_sha256':digest,'cpu_mj_step_calls':0,'external_force_max_abs':0,
            'training_type':learned['training_type'],'training_physics':learned['physics'],
            'training_cpu_mj_step_calls':learned['cpu_mj_step_calls'],
            'from_random_weights_walking_achieved':scratch,
            'training_transitions':learned['timesteps'],'adam_steps':learned['adam_step_counters'],
            'native_physics_time_checked':scratch,
            'files':{str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in [run/'reloaded-all-trajectories.npz',run/'result.json',training/'policy.zip',training/'result.json']}}
    (run/'independent-verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
```

</details>
