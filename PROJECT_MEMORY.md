# UniVTAC / ACT `insert_hole` 项目长期记忆与状态存档

> 更新时间：2026-12-14

## 1. 基础设施与红线
- **跳板机**：`james@43.110.58.72`，Ubuntu 24.04，2 核 / 894 MB 内存，无 GPU。大文件传输必须 `split -b 32m` 分片。
- **Colab（L4 GPU）**：会话名 `isaac`，`export PATH=$HOME/colabenv/bin:$PATH`；挂载 Google Drive `MyDrive/univtac/`（含 `ckpt.tgz`, `uipc_sm89.tgz`, `vcpkglib_sm89.tgz`, `stats.tgz`）。
  - 长任务用 `colab ssh -s isaac -- bash -c '...'` + `setsid nohup ... &` detached 启动，`colab download` 轮询日志。
  - 只允许单条 `colab ssh` 连接；遇 429 先 `colab ssh --force`。
  - `colab upload` 不会自动建父目录；上传/大下载期间不跑 `colab exec`。
  - 2026-12-15 状态：Colab 会话 `isaac` 已主动关闭止费，余额 **69.78 compute units**。已验证 `colab exec -s isaac -f /tmp/ka.py` 每 4 分钟保活可稳定运行 4+ 小时不掉线；评测时需安装 `setuptools_scm` + `ninja`，并将 venv 的 `nvidia/*/lib` 置顶到 `LD_LIBRARY_PATH` 以避免系统 python3.13 的 `libcusolver.so.11` 符号冲突。
- **新增增量实验结果（2026-12-15，总闭环集数 162→202）**：
  - `d100_long`（100 demos, 8000 steps, best val loss 0.064598 @ ep34）：clean **1/10 (10%)**，zero_both **0/10 (0%)**。
  - `d100_moddrop`（100 demos, 8000 steps, `TAC_DROPOUT_PROB=0.3`, best val loss 0.065669 @ ep34）：clean **0/10 (0%)**，zero_both **0/10 (0%)**。
  - 关键发现：加数据必须按比例加步数以保证 epoch 收敛深度；Modality Dropout 在欠拟合冷启动期有负迁移，应采用先收敛后微调的 curriculum schedule。
- **禁忌**：
  1. 不动 `10.193.127.223`（驱动 595 与 Omniverse RTX 全局不兼容，只读）。
  2. 训练与评测不能同卡并发。
  3. `pkill -f` 用方括号写法如 `pkill -f 'queue[3].sh'` 防止自杀。

## 2. 已修 Bug 回归清单
1. `cam_head` 别名：`deploy_policy.py` ~L130 必须保留 `"cam_head": cam_high`（`PATCH_CAM_ALIAS`）。
2. 维度对齐：`state_dim: 8→9`，`encode_obs` 取 `joint[:9]`，9→8 归约 `PATCH_9to8`。
3. 静默降级：`act_policy.py` 必须确保 `policy_last.ckpt` 和 `dataset_stats.pkl` 存在并检查 `All keys matched successfully`。
4. 官方 ckpt 8→9 展开：`adapt_official.py` → `official_univtac9 / official_vision9`。

## 3. 已有核心结果（勿重复跑）
- 官方 univtac（Vis+Tac）：9/20 = **45%**；官方 vision_only：5/20 = **25%**
- 官方扰动（选题 7）：屏蔽左 2/10 (20%)、屏蔽右 2/10 (20%)、双侧清零 2/10 (20%)、加噪 σ=0.15 4/10 (40%)
- 自训 4000 步：freeze 0/10, vision 0/18, ft 0/6, scratch 0/6, left 0/6, right 0/6, d10 0/6, d20 1/6
- 自训亮点：Tiny-ACT **2/8 = 25%**（参数 95.58→41.10M -57%，显存 -39%，延迟 -25%）；`cfg_long` 12000 步 **2/10 = 20%**（val loss 0.047321）
- 课题 3 `convert_new.py`：HoleSlot / Bar_Cubehole / Bar_Torus 全部 watertight, euler=2, 0 反向单元。

## 4. 对照 `TASK_SPEC.md` 的差距与可提升项
1. **评测集数差距**：任务要求“100 个固定 Episode”，目前为每组 6~20 集（总计 162 集），统计置信区间较宽。
2. **主实验自训 4000 步成功率偏低（0%）**：虽已用 12000 步（20%）和 Tiny-ACT（25%）证明链路与步数归因，但若想进一步拉高自训闭环成功率，可尝试 demo-100 / lr 调度对齐 / 更长步数 / delta 动作表示。
3. **选题七加分项**：任务提到“如果学有余力，还可以在训练过程中随机丢弃部分触觉输入（modality dropout），探索这种训练方式能否提高模型面对传感器异常时的鲁棒性”——目前仅做了评测阶段扰动，未做训练期 modality dropout。
4. **交付物**：Word（`进组实习任务实验报告.docx`）与 HTML 报告已在用户本地交付，后续若有新实验结果需同步更新图表和报告。
