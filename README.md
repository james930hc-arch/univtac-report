# UniVTAC / ACT `insert_hole` 视触觉操作进组实习成果汇报

本仓库归档了基于 **UniVTAC** 平台在强触觉精密装配任务 `insert_hole` 上的全链路复现、**全部 7 个探索选题对照实验**（累计 **202 集**闭环评测）、关键工程 Bug 修复、网格修复工具改造及增量消融实验。

---

## 一、核心实验结果一览（官方 vs 自训）

| 模型来源与配置 | 模态 | 数据量 | 训练步数 / Epoch | 最优 Val Loss | 闭环成功率 | 双侧触觉清零 |
|---|---|---:|---:|---:|---:|---:|
| **官方 `univtac`** | Vis + Tac | 官方 | 官方 | — | **9/20 (45%)** | 2/10 (20%) |
| **官方 `vision_only`** | 仅 Vision | 官方 | 官方 | — | **5/20 (25%)** | — |
| **我们 `Tiny-ACT`（选题 4）** | Vis + Tac | 50 条 | 4000 步 | — | **2/8 (25%)** | — |
| **我们 `cfg_long`（选题 5）** | Vis + Tac | 50 条 | 12000 步 / 96 ep | **0.0473** | **2/10 (20%)** | — |
| **我们 `d20`（选题 5）** | Vis + Tac | 20 条 | 4000 步 | 0.0880 | **1/6 (16.7%)** | — |
| **我们 `d100_long`（选题 5 增量）** | Vis + Tac | 100 条 | 8000 步 / 34 ep | 0.0646 | **1/10 (10%)** | 0/10 (0%) |
| **我们 `freeze`（主基线）** | Vis + Tac | 50 条 | 4000 步 / ~32 ep | 0.0640 | 0/10 (0%) | — |
| **我们 `d100_moddrop`（选题 7 进阶）** | Vis + Tac | 100 条 | 8000 步 / 34 ep | 0.0657 | 0/10 (0%) | 0/10 (0%) |

---

## 二、按七个课题组织的目录导航

| 目录 | 对应课题 | 核心内容与关键产出 |
|---|---|---|
| [`env_and_bugfixes/`](./env_and_bugfixes/) | 基础设施与 Bug 修复 | Colab L4 Isaac Sim 4.5 重建脚本（`rb2.py`、`clone_deps.sh`）及 `deploy_policy_fixed.py`（修复 `cam_head` 别名与 9→8 维归约） |
| [`topic1_freeze_vs_finetune/`](./topic1_freeze_vs_finetune/) | **选题一：触觉编码器冻结 vs 微调** | 冻结 vs 微调对照表、离线触觉清零敏感性（Q3 接触期峰值 20.64 mrad） |
| [`topic2_pretrained_vs_scratch/`](./topic2_pretrained_vs_scratch/) | **选题二：预训练触觉编码器是否必要** | 预训练加载 vs 随机初始化（scratch）收敛对照 |
| [`topic3_mesh_convert/`](./topic3_mesh_convert/) | **选题三：改进 `convert.py` 网格修复与诊断** | `convert_new.py` 源码及 3 个新物体 headless 实测（watertight、euler=2、0 反向单元） |
| [`topic4_tiny_act/`](./topic4_tiny_act/) | **选题四：更小的 ACT 是否仍然有效** | `Tiny-ACT` 参数 −57%、显存 −39%、延迟 −25%，闭环达 **25% (2/8)** |
| [`topic5_data_scaling/`](./topic5_data_scaling/) | **选题五：示范数据量与收敛深度** | 10/20/50/100 条示范与步数对照、`improve.py` 及 `d100_long` 训练/评测日志 |
| [`topic6_left_vs_right_tactile/`](./topic6_left_vs_right_tactile/) | **选题六：左右单侧触觉 vs 双侧触觉** | 单侧/双侧敏感性对称性与官方单侧屏蔽闭环对比（45% → 20%） |
| [`topic7_tactile_robustness_moddrop/`](./topic7_tactile_robustness_moddrop/) | **选题七：触觉鲁棒性与训练期 Modality Dropout** | 评测期遮挡/清零/加噪 + 训练期 30% 随机触觉丢弃（`d100_moddrop`）实测日志与分析 |
| [`docs/`](./docs/) | 完整文档 | 任务需求原文（`TASK_SPEC.md`）与增量实验增补报告（`INC_EXPERIMENT_ADDENDUM.md`） |

---

## 三、大文件（权重 / 数据集 / 编译快照）存储说明

受 GitHub 单文件 100 MB 限制，以下大文件统一存放在 **Google Drive (`MyDrive/univtac/`)**：
- 预训练权重与官方/自训 checkpoint（`ckpt.tgz`，675 MB；单模型 `policy_best.ckpt` ~382 MB）
- `pyuipc` sm_89 编译快照与依赖库（`uipc_sm89.tgz`、`vcpkglib_sm89.tgz`、`stats.tgz`）
- `insert_hole` 100 条原始 hdf5 示范数据（~13 GB，可通过 `bash data/download.sh --task insert_hole --version 45 --checkpoint` 一键拉取）
