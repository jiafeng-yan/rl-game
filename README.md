# 连续控制任务上的深度强化学习算法对比研究

在 MuJoCo 的两个连续控制任务上，用 **PPO / SAC / TD3 / DDPG** 做一次可复现的系统对比：66 次独立训练、
675 万环境交互步、固定随机种子与统一评估协议，并自带可一键重建的中文报告（35 页）。

主场景是 **Walker2d-v5**（双足前向行走，学不好的典型），对照场景是 **HalfCheetah-v5**（奔跑，奖励密集），
两者观测 17 维、动作 6 维，构成一组天然的难度梯度。

**结论速览**

- 难场景 150k 步预算内**没有任何算法学出稳定步态**，但排序清晰：SAC ≈ TD3 > PPO > DDPG（终评 584 / 573 / 380 / 113）；
- 奖励密集的 HalfCheetah 上，off-policy 的样本效率优势是数量级的：SAC 终评 5,256，PPO 只有 158（**33 倍**）；
- 同一算法内调参可以改变量级：SAC 学习率 3e-4 → 3e-3 把终评从 3,556 提到 6,877（**+93%**），但仍远小于换算法的差距；
- `batch_size` 从 128 到 1024 的全部差异都小于该轴的种子极差——**不敏感的参数怎么调都是在噪声里打转**；
- 跨种子方差必须与均值一起看：DDPG 在 HalfCheetah 上的种子极差达 1,240，PPO 在同环境上的极差是均值的 2.6 倍。

![Walker2d-v5 学习曲线](results/figures/curves_main.png)

## 交付物

| 文件 | 内容 |
| --- | --- |
| [`docs/report.pdf`](docs/report.pdf) / [`docs/report.docx`](docs/report.docx) | 完整中文报告（35 页：公式、图表、参考文献、附录） |
| [`results/summary.json`](results/summary.json) | 全部 66 次 run 的汇总指标（报告里每个数字的来源） |
| [`results/figures/`](results/figures) | 23 张报告配图（学习曲线、样本效率、消融、扫描、行为拼图等） |
| [`results/tables/`](results/tables) | 逐 run 与按算法聚合的 CSV，可直接用 pandas 复核 |
| [`results/videos/`](results/videos) | 24 个训练完成的策略渲染视频 |

## 1. 环境配置

需要 Python 3.10。MuJoCo 的二进制随 `mujoco` pip 包一起安装，**不需要**单独装 MuJoCo 或设置 `MUJOCO_PY_MUJOCO_PATH`。

```bash
conda create -n rl_gym python=3.10 -y
conda activate rl_gym
pip install -r requirements.txt

# 可选：GPU 版 PyTorch（默认配置会让 SAC/TD3/DDPG 走 CUDA，PPO 留在 CPU）
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126

# 可选：把 docx 转成 PDF 需要 LibreOffice（soffice 在 PATH 中）
```

本项目验证过的版本组合（其余版本未测试）：

| 组件 | 版本 | 组件 | 版本 |
| --- | --- | --- | --- |
| Python | 3.10.16 | Stable-Baselines3 | 2.6.0 |
| Gymnasium | 1.1.1 | PyTorch | 2.6.0 (CUDA 12.6) |
| MuJoCo | 3.17.0 | 硬件 | Ryzen 7 5800H · RTX 3070 Laptop · 16 GB |

自检：

```bash
python -c "import gymnasium, mujoco, stable_baselines3, torch; \
print(gymnasium.__version__, mujoco.__version__, stable_baselines3.__version__, torch.__version__)"
```

> 无显示器的 Linux 服务器渲染视频时，需要给 MuJoCo 指定后端，例如 `MUJOCO_GL=egl`（或 `osmesa`）。

## 2. Quick start

所有命令都在仓库根目录执行，并让 Python 找到 `src`：

```bash
export PYTHONPATH=src          # Windows PowerShell: $env:PYTHONPATH="src"
```

**A. 不训练，先看结果**（需要 LibreOffice）

```bash
python -m rl_class.make_report        # 读 results/summary.json → 重新生成 docs/report.pdf
open docs/report.pdf                  # macOS: open / Linux: xdg-open / Windows: start
```

**B. 最小训练闭环**（约 40 秒，20k 步）

```bash
python -m rl_class.train --algo ppo --env-id Walker2d-v5 --seed 0 --timesteps 20000 --exp smoke
#   → results/runs/smoke/ppo/Walker2d-v5/seed0/{eval.csv, final_model.zip, run_meta.json}
python -m rl_class.record_video --exp smoke --no-montage
#   → results/videos/smoke_ppo_Walker2d-v5_seed0.mp4
```

**C. 跑测试**

```bash
pip install pytest && pytest -q       # 13 passed：矩阵完整性、断点判定、评估排期、分组逻辑
```

## 3. 实验矩阵

| 实验 | 环境 | 算法 | 种子 | 预算/run | run 数 | 用途 |
| --- | --- | --- | --- | --- | --- | --- |
| `main` | Walker2d-v5 | PPO / SAC / TD3 / DDPG | 3 | 150k | 12 | 挑战场景主对比 |
| `halfcheetah` | HalfCheetah-v5 | PPO / SAC / TD3 / DDPG | 3 | 120k | 12 | 难度对照 |
| `ablation` | HalfCheetah-v5 | PPO / SAC / TD3 各 3 臂 | 2 | 60k | 18 | 机制/工程细节消融 |
| `ppo_rollout` | Walker2d / HalfCheetah | PPO × 3 种 rollout 长度 | 3 | 150k / 120k | 12 | 超参与预算的耦合 |
| `hp_sweep` | HalfCheetah-v5 | SAC × 学习率 3 值 / batch_size 3 值 | 2 | 60k | 12 | 单参数敏感性 |

合计 **66 次训练、6,750,000 个环境交互步**，累计单进程训练算力 20.7 小时。

完整复现（每条命令都可中断后重跑，已完成的 run 会被跳过）：

```bash
python -m rl_class.run_experiments --exp main --workers 4
python -m rl_class.run_experiments --exp halfcheetah --workers 4
python -m rl_class.run_experiments --exp ablation --workers 4
python -m rl_class.run_experiments --exp ppo_rollout --workers 6
python -m rl_class.run_experiments --exp hp_sweep --workers 6

python -m rl_class.record_video --exp main          # 视频与行为拼图（拼图要在汇总之前）
python -m rl_class.record_video --exp halfcheetah

python -m rl_class.analyze                           # 汇总 + 全部图表 → results/
python -m rl_class.make_report                       # docx + pdf
```

> 不要显式传 `--device`：它会被写进 run 的 `hparams.device`，让已有存档被判定为"配置不一致"而重跑。
> 设备分配由 `configs.ALGO_DEVICE` 决定（PPO→CPU，SAC/TD3/DDPG→CUDA，依据是一次 4×2 的设备探针）。

## 4. 结果与分析

终评 = 训练结束后 20 个固定种子的确定性回合均值；中期峰值 = 训练过程中最高的 5 回合评估；AUC = 学习曲线下面积。

**主实验（3 种子）**

| 环境 | 算法 | 终评均值 ± std | 中期峰值 | AUC | 训练时长 | 种子极差 |
| --- | --- | --- | --- | --- | --- | --- |
| Walker2d-v5 | **SAC** | **584.3 ± 139.1** | 682.6 | 341.0 | 51.9 min | 247.6 |
| Walker2d-v5 | TD3 | 573.3 ± 222.9 | 758.5 | 369.4 | 27.3 min | 443.4 |
| Walker2d-v5 | PPO | 380.0 ± 16.1 | 366.3 | 267.0 | 1.9 min | 32.1 |
| Walker2d-v5 | DDPG | 113.2 ± 78.3 | 313.8 | 77.8 | 29.5 min | 145.9 |
| HalfCheetah-v5 | **SAC** | **5,256.2 ± 419.6** | 5,259.1 | 2,868.4 | 47.5 min | 808.0 |
| HalfCheetah-v5 | TD3 | 4,653.6 ± 514.0 | 4,848.6 | 2,236.2 | 23.8 min | 1,019.8 |
| HalfCheetah-v5 | DDPG | 4,366.9 ± 698.3 | 4,762.5 | 2,667.2 | 25.8 min | 1,240.4 |
| HalfCheetah-v5 | PPO | 158.4 ± 222.3 | 305.0 | 70.5 | 2.0 min | 409.9 |

几点读法：

- **SAC 与 TD3 在 Walker2d 上差 11 分、而各自的种子标准差是 139 与 223**——两者不可区分，正确结论是"并列"，
  而不是"SAC 更好"。报告中所有组间比较都给了 95% t 区间与种子极差。
- PPO 的训练时长只有 2 分钟，因为它跑在 CPU 上且不做梯度步重放；**跨设备吞吐不可直接比较**，
  表里的时长仅用于同设备内的比较（GPU 组内 TD3 约为 SAC 的 1.9 倍）。
- PPO 在 HalfCheetah 上的终评只有 158：这是"预算与更新次数失配"的典型症状，`ppo_rollout` 实验专门证明了这一点
  （n_steps 2048 → 512 使终评从 309.5 升到 380.0）。

**消融与单参数扫描（HalfCheetah，60k，2 种子）**

| 实验 | 配置 | 终评 | 相对同预算基线 |
| --- | --- | --- | --- |
| 消融 | PPO 基线 / `n_envs=1` | 129.5 / 376.2 | +190.6% |
| 消融 | PPO + 观测/奖励归一化 | −24.0 | 归一化并非无条件正确 |
| 消融 | SAC 基线 / 学习率 1e-3 | 3,556.2 / 4,775.8 | +34.3% |
| 消融 | SAC 关闭自动熵温度 | 3,238.4 | −8.9%（落在噪声内） |
| 消融 | TD3 基线 / 去掉延迟更新 | 3,191.4 / 3,700.4 | +15.9%（落在噪声内） |
| 消融 | TD3 去掉目标策略平滑 | 2,408.8 | −24.5% |
| 扫描 | SAC 学习率 1e-4 / 1e-3 / 3e-3 | 1,051.1 / 4,775.8 / **6,877.1** | −70.4% / +34.3% / **+93.4%** |
| 扫描 | SAC batch_size 128 / 512 / 1024 | 3,722.7 / 3,569.4 / 3,676.3 | +4.7% / +0.4% / +3.4% |

**学习率是主导轴**：3e-3 不仅均值最高（6,877.1），种子标准差还最小（163.0），而 1e-4 直接崩到 1,051.1。
`batch_size` 整轴跨度只有 166.5，小于该轴自己的种子极差（最大 1,043.7），属于噪声范围。

![SAC 单参数扫描](results/figures/hp_sweep.png)

一个顺带的可复现性证据：扫描实验里 `lr=1e-3` 这一臂与消融实验的同名臂配置完全相同，
两次独立训练在种子 0/1 上给出的终评**逐一相同**（5,237.9 / 4,313.7），说明固定种子下整条流水线是逐位可复现的。

## 5. 代码结构

```
src/rl_class/
├── configs.py          # 环境/算法/超参数/预算的唯一事实来源
├── common.py           # 环境构造、向量化、模型构建、带 CSV 日志的评估回调
├── train.py            # 单次训练入口（20 回合最终评估、奖励分解、元数据落盘）
├── run_experiments.py  # 实验矩阵 + 进程池并行 + 断点续跑 + 设备分配
├── analyze.py          # 指标汇总，学习曲线/样本效率/稳定性/消融/扫描全部图表
├── record_video.py     # 策略渲染 mp4 + 行为帧拼图
├── report_data.py      # 报告数据准备（所有数字均来自 summary.json）
├── report_body_a.py    # 报告正文：封面、摘要、目录、第 1–5 章
├── report_body_b.py    # 报告正文：第 6–9 章、参考文献、附录
├── report_style.py     # docx 排版工具（字体、题注、表格、公式渲染）
└── make_report.py      # 组装 docx → PDF
tests/                  # 矩阵完整性、is_done 判定、评估排期、分组逻辑
```

## 6. 可复现性设计

- **种子**：每个 run 固定 `torch` / `numpy` / 环境种子；向量化环境第 i 个子环境用 `seed+i`。
- **评估**：确定性动作，固定评估种子 10000–10019；中期每 10k 步评估 5 回合，结束时 20 回合终评。
  终评与中期曲线是两个独立量，不会把终评塞回曲线的最后一个点。
- **断点续跑**：`DONE` 只是必要条件，还会校验 `run_meta.json` 的 timesteps/hparams/suffix、`eval.csv`
  至少一行、`final_model.zip` 是否存在。中断后重跑同一条命令即可。
- **矩阵同源**：launcher、`analyze` 的完整性检查、报告附录命令都从 `build_matrix()` 派生，
  避免"文档里的 run 数"与"磁盘上的 run 数"漂移。
- **数字同源**：报告里的每个数字都由 `results/summary.json` 计算，没有手抄。

## 7. 已知限制

- 预算偏短：Walker2d 在 150k 步内学不出稳定步态，本文结论是"同等预算下的相对排序"与"样本效率"，不是"最终最优性能"；
- 主实验只有 3 个种子，消融/扫描只有 2 个：95% t 区间很宽，均值差在 10% 以内时应视为不可区分；
- 设备混合调度：PPO 在 CPU、其余在 GPU，墙钟时间只能同设备比较；
- 超参数扫描只覆盖了 SAC 的两条轴，其余算法与其余参数的敏感性未测量。

## 8. 关于 `results/runs`

仓库**不包含** `results/runs/`（约 265 MB 的模型、TensorBoard 事件与逐 run 日志）、`results/logs/`
和历史归档，它们都能用上面的命令重新生成。因此：

- 直接读 `docs/report.pdf`、`results/summary.json`、`results/figures/`、`results/tables/` 即可看到全部结论；
- 若本地没有 `results/runs`，**不要**直接运行 `python -m rl_class.analyze`——它会用空结果覆盖已提交的
  `summary.json`；要试跑请加 `--out-dir results/_smoke`，或先跑训练再汇总。
