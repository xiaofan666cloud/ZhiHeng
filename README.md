# 智算中心训练任务算力调度建模项目

本项目对异构 GPU 集群中的训练任务进行节点选择与起始时段联合调度：在任务唯一、非抢占、连续占用、GPU/显存容量、节点可用窗口、释放/截止时间与峰值利用率约束下，最大化按时完成任务数，并在同完成数下兼顾高优先级任务、降低电费与峰值、均衡节点负载。

## 1. 目录结构

```
ZhiHeng/
├─ data/
│  ├─ instance_small.json     # 单位时长/单位 GPU，8 任务，穷举验证
│  ├─ instance_tiny.json      # 2 节点 5 个多 GPU 任务，MILP 穷举验证
│  ├─ instance_main.json      # 主算例，56 任务，完成率约 85.7%
│  └─ instance_large.json     # 120 任务，规模实验
├─ src/
│  ├─ instance.py             # Node/Task/Instance 数据类与生成器
│  ├─ checker.py              # 独立可行性校验器
│  ├─ metrics.py              # 统一指标口径
│  ├─ milp.py                 # 时间索引多 GPU MILP（主模型）
│  ├─ mcmf.py                 # SPFA 最小费用流、精确特例、松弛+修复、反例
│  ├─ greedy.py               # 优先级/EDF/能效贪心与多起点
│  ├─ exhaustive.py           # 小算例穷举
│  ├─ make_instances.py       # 生成 data/instance_*.json
│  ├─ experiments.py          # 分阶段实验、JSONL 落盘、resume
│  ├─ plots.py                # 9 张 300 dpi 中文图
│  ├─ report.py               # 中文 Word 报告
│  ├─ export_excel.py         # results/结果汇总.xlsx
│  └─ docx_writer.py          # 零依赖 DOCX 生成器（lxml + zipfile）
├─ results/
│  ├─ runs.jsonl              # 每个 run 一行，支持断点续跑
│  ├─ all_runs.csv            # 全部 run 汇总
│  ├─ 结果汇总.xlsx           # 多 sheet Excel 汇总
│  ├─ main_result.csv
│  ├─ priority_strategies.csv
│  ├─ tightness_sensitivity.csv
│  ├─ energy_sensitivity.csv
│  ├─ peak_sensitivity.csv
│  ├─ algorithm_comparison.csv
│  ├─ verification.json
│  ├─ main_analysis.json
│  ├─ schedules/*.csv         # 每个 run 的任务级调度表
│  └─ logs/*.log              # 带时间戳的运行日志
├─ figures/                   # 9 张 300 dpi PNG
├─ report/
│  └─ 智算中心训练任务算力调度_建模报告.docx
├─ PROMPT_VSCode.md
├─ requirements.txt
└─ README.md
```

## 2. 环境依赖

- Windows，PowerShell，路径含中文；
- Python 3.13；
- `numpy`、`pandas`、`scipy`（含 `scipy.optimize.milp` / HiGHS）、`matplotlib`、`Pillow`、`lxml`、`openpyxl`（见 `requirements.txt`）。

本项目**不依赖 python-docx**：报告由 `src/docx_writer.py` 直接写 OOXML 生成标准 `.docx`，可在 Word/WPS/LibreOffice 打开。若环境允许，也可自行安装 `python-docx`，但项目代码不需要。

## 3. 快速开始

```powershell
cd D:\item_class\ZhiHeng

# 1) 生成算例（固定 seed，可复现）
python -m src.make_instances

# 2) 先做 smoke test：1 个 scheme × 1 个算法，应在 2 分钟内完成
python -m src.experiments --stage smoke

# 3) 分阶段运行（推荐）
python -m src.experiments --stage main
python -m src.experiments --stage priority
python -m src.experiments --stage tightness
python -m src.experiments --stage energy
python -m src.experiments --stage peak
python -m src.experiments --stage algorithms
python -m src.experiments --stage verification

# 或一次跑完（内部仍是逐 run 落盘、可 resume）
python -m src.experiments --stage all

# 4) 出图与报告
python -m src.plots
python -m src.report
python -m src.export_excel
```

### 断点续跑与筛选

```powershell
# 默认读取 results/runs.jsonl，跳过已完成 run
python -m src.experiments --stage priority --scheme tier
python -m src.experiments --stage algorithms --algo milp

# 强制重跑（会覆盖同 run_id 的旧记录；CSV 自动去重）
python -m src.experiments --stage priority --no-resume

# 只跑某个权重方案 / 某个算法
python -m src.experiments --stage energy
```

每个 run 的关键约束：

- MILP 必有 `time_limit`：主算例 120 秒，灵敏度 90 秒，大算例 120 秒；
- 主算例与优先级对比使用 `mip_rel_gap=1e-6`，灵敏度实验记录实际 gap；
- 每个 run 立即写入 `results/runs.jsonl` 并 flush；
- 每个 run 单独记录 `run_id, instance, scheme, algorithm, status, count, weighted, high_priority_rate, energy_kwh, energy_cost, peak_util, load_cv, avg_wait, runtime_s, mip_gap, n_vars, n_cons, seed`；
- 控制台与 `results/logs/experiments_*.log` 均带时间戳；
- 所有调度先通过 `src/checker.py` 再计算指标。

## 4. 模型说明

### 4.1 时间扩展网络最小费用流（MCMF）

- **精确特例 A**：所有任务 `duration=1, gpus=1`。构造 `S→任务→(节点,时段)→K` 的运输网络，任务弧与分配弧容量为 1，节点—时段→K 容量为该节点 GPU 数，MCMF 精确。
- **精确特例 B**：每个任务固定一个起始时段且 `gpus=1`。用“时间结点 + 空闲弧 + 任务区间弧 + 容量变化虚拟源汇”的区间流构造，MCMF 精确。
- **松弛/启发式**：一般多 GPU、多候选起始问题中，若对每个 start 都建任务弧，同一任务可能被重复选择；若把任务视为 1 个 GPU 单位，多 GPU 任务可能被拆分。`src/mcmf.py` 明确将其标注为“松弛+修复”：流值只作为上界，后处理为每个任务只保留一个 start 并分配到具体节点，最后必须通过 checker。

报告第 3 节给出两个反例：同一任务在两个 start 各被选中一次；两个 `g=2` 任务在容量 2 的节点上被松弛流同时排入。

### 4.2 多 GPU 时间索引 MILP（主模型）

决策变量：

- `x[i,n,s] ∈ {0,1}`：任务 i 在节点 n 的 s 时段启动；
- `y[i] ∈ {0,1}`：任务 i 按时完成；
- `u[n,t] ∈ {0,1}`：节点 n 在 t 时段开机；
- `z ≥ 0`：全系统峰值利用率。

约束：任务至多一次、可行起始窗口、每节点每时段 GPU/显存容量、节点窗口、峰值线性化、`x ≤ u` 加强割。

目标：

```
max  B·Σy + P·Σw_i y_i - λ_E·电费 - λ_Q·z
```

默认 `B=1e6, P=1e3, λ_E=1, λ_Q=50`，实现“完成数 → 加权完成数 → 电费 → 峰值”的字典序。另设“优先级优先”模式 `B=0, P=1e4` 作对照。

### 4.3 独立 checker

`src/checker.py` 与求解器解耦，逐项检查：字段完整、任务/节点编号合法、任务至多一次、起始时段整数且在时域内、释放/截止、节点窗口、单任务 GPU/显存、每节点每时段 GPU/显存、连续占用与记录时长一致性。任何失败即判定不可行。

## 5. 算例与主要结果

主算例：4 个异构节点（2×8 卡 A100、4 卡 H800、4 卡 A100），56 个任务，总需求 900 GPU·时段，节点容量 784 GPU·时段，工作负载比 1.148。

关键结果（以 `results/summary.json` 为准）：

| 指标 | 数值 |
|---|---|
| MILP 完成数 | 48 / 56（85.7%） |
| 加权完成数 | 142 |
| 高优先级完成率 | 86.7% |
| 总能耗 | 约 424.7 kWh |
| 电费 | 约 327.3 元 |
| 峰值利用率 | 100% |
| 负载 CV | 0.199 |
| 平均等待 | 1.25 时段 |
| 求解时间 | 约 6 秒 |
| MIP gap | 4.1e-5 |

优先级策略（完成数优先）：均匀权重加权 136，三档优先级 142，截止压力 138；优先级优先模式完成 47 个、加权 143，体现“多完成一个任务”与“高优先级任务”之间的取舍。

能耗灵敏度中 λ_E=0→1 使能耗约 429.8→418.7 kWh、电费约 337.4→322.8 元、低谷能耗占比 35.5%→38.6%；λ_E≥5 的解受 MILP 相对 gap 影响，作为边界参考（报告图8）。**曾尝试用 gap=1e-6 重跑能耗灵敏度，但因系统权限策略被拒绝，该重跑未执行；现有 λ_E≥5 结果仍基于执行时的 gap≈1e-3，仅作边界参考，不据此下结论。** 峰值项在该算例中峰值恒为 100%（容量瓶颈），但负载 CV 可从 0.201 降到 0.153，说明峰值项主要改善负载均衡。

## 6. 图表与报告

- `figures/fig1_time_expanded_network.png`：时间扩展网络示意；
- `figures/fig2_gantt_main.png`：主算例甘特图；
- `figures/fig3_priority_comparison.png`：优先级策略对比；
- `figures/fig4_tightness_sensitivity.png`：截止时间灵敏度；
- `figures/fig5_energy_sensitivity.png`：能耗/电价灵敏度（报告图8）；
- `figures/fig6_algorithm_comparison.png`：MILP/MCMF/贪心对比；
- `figures/fig7_peak_tradeoff.png`：峰值—能耗权衡；
- `figures/fig8_mcmf_counterexample.png`：MCMF 反例；
- `figures/fig9_node_utilization.png`：节点利用率热力图。

报告：`report/智算中心训练任务算力调度_建模报告.docx`，正文约 22 页（A4/12pt/1.5 倍行距估算），含 9 张图、25 张表（含 13 个公式表）、13 个公式，数字均由 `results/` 自动读取。

所有 **24 个 run 的 `checker_ok` 均为 True**；保存的 23 个调度表已用独立 checker 重新逐项校验，0 失败。

## 7. 复现与参数

- 主算例 seed=2027，`n_tasks=56, tightness=0.30, batch_sigma=1.2`；
- 大算例 seed=2027，`n_tasks=120, tightness=0.55, batch_sigma=2.0`；
- 小算例 seed=19，8 个单位任务，3 个时段；
- tiny 算例 seed=11，5 个多 GPU 任务。

所有随机性均由 `numpy.random.default_rng(seed)` 控制。

## 8. 已知限制

- 任务非抢占、单节点、连续占用，不支持迁移/抢占/分布式训练；
- 显存按总量统计，不考虑碎片、NVLink、网络带宽；
- MCMF 一般情形只是松弛/启发式，不能声称精确；
- MILP 为 NP-hard，大规模算例在时间上限内可能只有带 gap 的可行解；
- 任务时长、到达与电价视为确定，未考虑不确定性。

## 9. 结果文件说明

- `results/runs.jsonl`：每个 run 一行完整记录，断电/中断后可 resume；
- `results/all_runs.csv`：全部 run 的汇总表；
- `results/结果汇总.xlsx`：按实验分 sheet 的 Excel 汇总；
- `results/main_analysis.json`：主算例指标与 checker 结果；
- `results/schedules/*.csv`：每个 run 的任务级调度表（task/node/start/end/duration/gpus/...）；
- `results/logs/*.log`：带时间戳的运行日志；
- `results/verification.json`：MCMF 精确特例、穷举验证与反例；
- `results/summary.json`：报告使用的汇总数据。
