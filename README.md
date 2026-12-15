# UniVTAC `insert_hole` 视触觉操作：全链路复现、七课题消融与机理归因

> **汇报人**：张鹤成 | **任务**：基于 UniVTAC 平台的强触觉精密装配任务（`insert_hole`）全链路复现与探索  
> **实验规模**：全部 **7 个探索选题**全覆盖 + 额外增量实验，累计 **202 集**闭环仿真评测  
> **完整图文版实验报告**：[点击阅读 `docs/FULL_EXPERIMENT_REPORT.md`](./docs/FULL_EXPERIMENT_REPORT.md) ｜ **大文件与权重下载**：[Google Drive 共享文件夹](https://drive.google.com/drive/folders/1SPoYH4chHnb0Kt9PSvIBQJGayHYMN0Pq?usp=sharing)

---

## 一、30 秒看懂：核心成果与三步科学归因

![闭环成功率总览](./figures/fig_success.png)

围绕亚毫米级强触觉装配任务 `insert_hole`，我在受限算力（Colab L4）下独立打通了 **Isaac Sim 4.5 + UIPC 接触仿真 → 数据转换 → ACT 策略训练 → 闭环评测** 全链路，并按**“验证基线 → 诊断异常 → 提炼机理”**的科研闭环推进了全部 7 个选题：

1. **第一步：验证仿真链路与触觉模态价值（主实验 + 选题 6/7）**
   - 同一闭环环境下，官方视触觉策略（Vis+Tac）达到 **45%（9/20，高于论文自报 39%）**，显著优于纯视觉（Vision-only）的 **25%（5/20）**。
   - 评测期屏蔽左、右任一单侧或双侧触觉，成功率均骤降至 **20%（2/10）**；加噪（σ=0.15）仍保持 **40%（4/10）**，证实策略高度依赖双侧触觉协同且具备一定抗噪能力。
2. **第二步：定位“默认 4000 步全 0%”的根因（排除 Bug，锁定欠拟合与容量过剩）**
   - **排除代码/环境 Bug**：同一套评测脚本跑官方权重拿到 45%；同一套训练代码将步数拉长至 12000 步（96 epoch）后，自训成功率从 **0% 跃升至 20%（2/10）**。
   - **轻量化反向增益（选题 4）**：在保持 `hidden_dim=512` 对齐预训练编码器约束下，将参数量压缩 **57%**（95.58M → 41.10M）、显存降 **39%**、推理延迟降 **25%**，`Tiny-ACT` 在同等 50 条 + 4000 步下闭环达 **25%（2/8）**，反超原版大模型。
   - **收敛深度决定闭环门槛（选题 5 + 增量）**：100 条示范训 8000 步仅覆盖 34 epoch（val loss 0.0646，闭环 10%），低于 50 条 12000 步（96 epoch，val loss 0.0473，闭环 20%）；在欠拟合期直接引入 30% 训练期触觉随机丢弃（Modality Dropout）会产生负迁移（10%→0%）。
3. **第三步：揭示物理机理与方法论陷阱，交付可复用工程资产**
   - **物理机理**：离线清零探针显示，触觉特征响应高度集中在 **Q3 接触阶段（峰值 20.64 mrad）**。
   - **方法论陷阱**：离线 L1 无法区分 45% 与 0% 的权重（官方 t=80 误差 27.99 vs 自训 4.54 mrad），根因是绝对位置契约 `action[t] ≡ qpos[t+1]`（单步位移 0.49 mrad）极易让欠拟合模型陷入“近似复制当前状态”的局部最优。
   - **工程资产**：修复代码库 4 个静默 Bug（[`env_and_bugfixes/`](./env_and_bugfixes/)），并重构 headless 网格修复与诊断工具 [`convert_new.py`](./topic3_mesh_convert/convert_new.py)（3 个新物体均实现 watertight、euler=2、**0 反向单元**）。

---

## 二、核心机理与诊断图解

| 1. 触觉贡献集中在 Q3 接触阶段 | 2. 离线 L1 与闭环表现的反差 | 3. Headless 网格修复与诊断 |
| :---: | :---: | :---: |
| ![触觉阶段敏感性](./figures/fig_tac_phase.png) | ![离线误差与闭环反差](./figures/fig_indist.png) | ![网格修复诊断对比](./figures/fig_convert.png) |
| 接触期敏感度峰值达 **20.64 mrad** | 绝对位置契约导致“复制当前状态”陷阱 | 3 个新物体均实现 **0 反向单元** |

---

## 三、定量对比总表（官方 vs 自训，共 202 集闭环）

| 实验组 | 配置说明 | 闭环成功率 | 核心结论 |
|---|---|---:|---|
| **官方视触觉基线** | `univtac`（Vis+Tac） | **45% (9/20)** | 验证评测环境正确（高于论文 39%） |
| **官方纯视觉基线** | `vision_only`（无触觉） | **25% (5/20)** | 触觉带来 **+20%** 绝对提升 |
| **触觉鲁棒性（选题 7）** | 官方模型：屏蔽左 / 右 / 双侧 / 加噪 | **20% / 20% / 20% / 40%** | 抗轻度噪声，高度依赖双侧触觉 |
| **轻量化改进（选题 4）** | 自训 `Tiny-ACT`（参数 **−57%**，4000 步） | **25% (2/8)** | **自训最高**，显存 −39%，延迟 −25% |
| **长步数归因（选题 5）** | 自训 50 条 × 12000 步（96 ep，val 0.0473） | **20% (2/10)** | 相对 4000 步（0%）跃升 **+20%** |
| **数据与步数对照（增量）** | 自训 100 条 × 8000 步（34 ep，val 0.0646） | **10% (1/10)** | 双侧清零跌至 **0%**；证实在低 lr 下 epoch 不足 |
| **默认超参基线（选题 1/2/6）** | 自训 50 条 × 4000 步（~32 ep，val 0.0640） | **0% (0/10)** | 95.6M 模型严重欠拟合，陷入 L1 复制陷阱 |

---

## 四、七个课题详细报告与代码导航

| 目录 | 对应课题 | 核心内容与产出 |
|---|---|---|
| [`docs/FULL_EXPERIMENT_REPORT.md`](./docs/FULL_EXPERIMENT_REPORT.md) | **完整图文版实验总报告** | 汇总全部 7 选题、202 集闭环数据、Bug 清单与机理分析 |
| [`topic1_freeze_vs_finetune/`](./topic1_freeze_vs_finetune/) | **选题一：触觉编码器冻结 vs 微调** | 冻结 vs 微调对照表 + Q3 接触期敏感性峰值分析 |
| [`topic2_pretrained_vs_scratch/`](./topic2_pretrained_vs_scratch/) | **选题二：预训练触觉编码器是否必要** | 预训练加载 vs 随机初始化收敛对比 |
| [`topic3_mesh_convert/`](./topic3_mesh_convert/) | **选题三：改进 `convert.py` 网格修复与诊断** | `convert_new.py` 源码 + 3 物体 headless 实测（0 反向单元） |
| [`topic4_tiny_act/`](./topic4_tiny_act/) | **选题四：更小的 ACT 是否仍然有效** | Tiny-ACT 参数/显存/延迟/成功率完整基准（25%） |
| [`topic5_data_scaling/`](./topic5_data_scaling/) | **选题五：示范数据量与收敛深度影响** | 10/20/50/100 条对照 + `improve.py` + `d100_long` 日志 |
| [`topic6_left_vs_right_tactile/`](./topic6_left_vs_right_tactile/) | **选题六：左右单侧触觉分别提供什么信息** | 单侧/双侧对称性探针与单侧屏蔽闭环结果 |
| [`topic7_tactile_robustness_moddrop/`](./topic7_tactile_robustness_moddrop/) | **选题七：触觉缺失/噪声鲁棒性与 Modality Dropout** | 评测期扰动 + 训练期 30% 随机丢弃实测日志 |
| [`env_and_bugfixes/`](./env_and_bugfixes/) | **环境重建与 4 个静默 Bug 修复** | Colab L4 重建脚本 + `deploy_policy_fixed.py` |

---

## 五、进组第一个月可落地研究计划

| 研究假设 | 具体改动点 | 预期验证指标 |
|---|---|---|
| **H1：动作表示是 L1 局部最优的根源** | 将 `action[t] ≡ qpos[t+1]` 绝对关节角改为 **Delta / 相对动作表示** | 消除“复制当前状态”陷阱，4000 步自训闭环成功率突破 **30%+** |
| **H2：阶段感知融合 + Curriculum Dropout** | 仅在模型充分收敛（val loss < 0.05）后，按 10%→20% 渐进引入触觉随机丢弃 | 正常成功率不降，且双侧触觉清零下成功率从 20% 提升至 **35%+** |
| **H3：轻量化主干 + 充分调度** | 以 `Tiny-ACT`（41.1M）为主干，配合 Cosine LR 与 100 条示范训练 | 在更低显存开销下逼近或超越官方 45% 基线 |

---

*大体积权重（`ckpt.tgz` 675 MB）及 `pyuipc` sm_89 编译快照存放在 [Google Drive 共享文件夹](https://drive.google.com/drive/folders/1SPoYH4chHnb0Kt9PSvIBQJGayHYMN0Pq?usp=sharing)；`insert_hole` 100 条原始 hdf5 示范数据（~13 GB）可通过官方脚本 `bash data/download.sh --task insert_hole --version 45 --checkpoint` 从 ModelScope 一键拉取。*
