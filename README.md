# UniVTAC / ACT `insert_hole` 视触觉操作进组实习成果汇报

本仓库归档了基于 **UniVTAC** 平台在强触觉精密装配任务 `insert_hole` 上的全链路复现、**全部 7 个探索选题对照实验**（累计 **202 集**闭环评测）、关键工程 Bug 修复、网格修复工具改造及增量消融实验。

---

## 一、核心实验结果一览（官方 vs 自训）

| 模型来源与配置 | 模态 | 数据量 | 训练步数 / Epoch | 最优 Val Loss | 闭环成功率 | 双侧触觉清零 |
|---|---|---:|---:|---:|---:|---:|
| **官方 `univtac`** | Vis + Tac | 官方 | 官方 | — | **9/20 (45%)** | 2/10 (20%) |
| **官方 `vision_only`** | 仅 Vision | 官方 | 官方 | — | **5/20 (25%)** | — |
| **我们 `Tiny-ACT`（选题 4）** | Vis + Tac | 50 条 | 4000 步 | — | **2/8 (25%)** | — |
| **我们 `cfg_long`** | Vis + Tac | 50 条 | 12000 步 / 96 ep | **0.0473** | **2/10 (20%)** | — |
| **我们 `d20`（选题 5）** | Vis + Tac | 20 条 | 4000 步 | 0.0880 | **1/6 (16.7%)** | — |
| **我们 `d100_long`（增量）** | Vis + Tac | 100 条 | 8000 步 / 34 ep | 0.0646 | **1/10 (10%)** | 0/10 (0%) |
| **我们 `freeze`（主基线）** | Vis + Tac | 50 条 | 4000 步 / ~32 ep | 0.0640 | 0/10 (0%) | — |
| **我们 `d100_moddrop`（选题 7 进阶）** | Vis + Tac | 100 条 | 8000 步 / 34 ep | 0.0657 | 0/10 (0%) | 0/10 (0%) |

> **核心亮点**：
> - **触觉显著有效**：官方 Vis+Tac 45% vs Vision-only 25%；评测期遮挡/清零触觉骤降至 20%，加噪 σ=0.15 仍保持 40%。
> - **轻量化反向增益**：`Tiny-ACT` 参数量压缩 57%（95.58M → 41.10M）、显存 −39%、延迟 −25%，闭环达 25%。
> - **方法论发现**：离线 L1 无法区分 45% 与 0% 的权重（官方 27.99 vs 自训 4.54 mrad），根因在于 `action[t] ≡ qpos[t+1]` 绝对位置表示易陷入“复制当前状态”的局部最优；扩大数据量必须按比例拉长训练步数以保证 epoch 收敛深度。

---

## 二、仓库目录结构

- `docs/` — 完整汇报与归档文档
  - `docs/PHD_REPORT_GUIDE.md`：博导视角完整汇报指南（全量对照表 + 邮件模板 + 10 分钟 PPT 节奏 + 高频追问 Q&A）
  - `docs/INC_EXPERIMENT_ADDENDUM.md`：增量实验增补报告（`d100_long` & `d100_moddrop`）
  - `docs/TASK_SPEC.md`：进组实习任务需求原文
  - `docs/PROJECT_MEMORY.md`：环境配置、回归 Bug 清单与项目长期记忆
- `code/` — 按任务整理的可复用代码
  - `code/env_setup/rb2.py` & `clone_deps.sh`：Colab L4 上 Isaac Sim 4.5 / IsaacLab / cuRobo 环境重建脚本
  - `code/bugfixes/deploy_policy_fixed.py`：修复 `cam_head` 别名与 9→8 维动作归约（`PATCH_CAM_ALIAS` / `PATCH_9to8`）
  - `code/topic3_mesh_convert/convert_new.py`：选题三 headless 网格修复与诊断工具（watertight / euler=2 / 0 反向单元 / 耗时统计）
  - `code/topic7_and_long_train/improve.py`：长步数训练脚本
- `results/inc_results/` — 增量实验训练与 40 集闭环评测原始日志

---

## 三、大文件（权重 / 数据集 / 编译快照）存储说明

受 GitHub 单文件 100 MB 限制，以下大文件统一存放在 **Google Drive (`MyDrive/univtac/`)**，不提交至本仓库：
- 预训练权重与官方/自训 checkpoint（`ckpt.tgz`，675 MB；单模型 `policy_best.ckpt` ~382 MB）
- `pyuipc` sm_89 编译快照与依赖库（`uipc_sm89.tgz`、`vcpkglib_sm89.tgz`、`stats.tgz`）
- `insert_hole` 100 条原始 hdf5 示范数据（~13 GB，可通过 `bash data/download.sh --task insert_hole --version 45 --checkpoint` 一键拉取）
