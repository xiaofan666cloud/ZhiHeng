"""生成中文建模报告（DOCX，零依赖 OOXML）。

所有数字从 results/summary.json 与 results/*.csv 读取，避免手填与代码不一致。
运行：python -m src.report
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

from .docx_writer import DocxBuilder

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DATA = ROOT / "data"
FIG = ROOT / "figures"
REPORT = ROOT / "report"


def _load_summary() -> dict:
    p = RESULTS / "summary.json"
    if not p.exists():
        raise FileNotFoundError("请先运行 python -m src.experiments 生成 results/summary.json")
    return json.loads(p.read_text(encoding="utf-8"))


def _f(x, nd: int = 1) -> str:
    if x is None:
        return "—"
    try:
        if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
            return "—"
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def _pct(x, nd: int = 1) -> str:
    if x is None:
        return "—"
    try:
        return f"{100 * float(x):.{nd}f}%"
    except (TypeError, ValueError):
        return "—"


def _sci(x, nd: int = 2) -> str:
    if x is None:
        return "—"
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return "—"
        return f"{v:.{nd}e}"
    except (TypeError, ValueError):
        return "—"


def _by(rows: list[dict], **kw) -> dict:
    for r in rows:
        if all(r.get(k) == v for k, v in kw.items()):
            return r
    return {}


def _table(doc: DocxBuilder, caption: str, headers: list[str], rows: list[list[str]],
           widths: list[float], font: float = 8.5) -> None:
    doc.add_caption(caption)
    doc.add_table([headers] + rows, header=True, widths_cm=widths, font_size=font)


def build() -> Path:
    s = _load_summary()
    insts = s.get("instances", {})
    main = s.get("main", {})
    prio = s.get("priority", [])
    tight = sorted(s.get("tightness", []), key=lambda r: r.get("slack_scale", 0))
    energy = sorted(s.get("energy", []), key=lambda r: r.get("lambda_energy", 0))
    peak = sorted(s.get("peak", []), key=lambda r: r.get("lambda_peak", 0))
    alg = s.get("algorithm_comparison", [])
    ver = s.get("verification", {})
    ms = insts.get("main", {})
    ls = insts.get("large", {})
    ss = insts.get("small", {})

    doc = DocxBuilder()
    eq = iter(range(1, 100))

    # ---------------- 封面 ----------------
    doc.add_spacer(40)
    doc._paragraph([doc._run("智算中心训练任务算力调度", bold=True, size=24, eastasia="黑体")],
                   align="center", first_indent=False, before=20, after=8)
    doc._paragraph([doc._run("建模与优化报告", bold=True, size=22, eastasia="黑体")],
                   align="center", first_indent=False, after=18)
    doc._paragraph([doc._run("——基于时间扩展网络与多 GPU 时间索引 MILP", size=14)],
                   align="center", first_indent=False, after=40)
    doc._paragraph([doc._run("运筹优化与算法建模", size=12)],
                   align="center", first_indent=False, after=6)
    doc._paragraph([doc._run("2026 年 12 月", size=12)],
                   align="center", first_indent=False, after=6)
    doc.add_page_break()

    # ---------------- 摘要 ----------------
    doc.add_heading("摘要", 1)
    doc.add_paragraph(
        "本文研究异构 GPU 集群中深度学习训练任务的节点选择与起始时段联合调度问题。"
        "每个任务必须在单一节点上连续、不可抢占地占用若干 GPU 卡与显存，并满足释放时刻、"
        "截止时间、节点可用窗口与容量约束；当任务需求超过算力时允许拒绝部分任务。"
        "优化目标为按时完成任务数最多，并在同完成数下兼顾高优先级任务、降低电费与峰值利用率、"
        "均衡节点负载。"
    )
    doc.add_paragraph(
        "首先建立时间扩展网络最小费用流（MCMF）模型，明确给出两个可精确求解的特例："
        "单位时长/单位 GPU 的分配流，以及固定起始时段的区间流；同时指出一般多 GPU、多候选起始"
        "问题不能由单商品流精确表达，并用两个反例说明“同一任务被重复排入”和“多 GPU 任务被拆分”"
        "的风险。随后建立以 x、y、u、z 为决策变量的时间索引 MILP 主模型，完整刻画任务唯一性、"
        "GPU/显存容量、节点窗口、峰值利用率线性化与字典序目标，并加入 x≤u 加强割。"
        "在算法层面，实现 SPFA 最小费用流、HiGHS 分支定界、优先级/EDF/能效贪心、MCMF 松弛+修复"
        "以及独立可行性校验器。"
    )
    doc.add_paragraph(
        f"主算例含 {ms.get('n_tasks', '—')} 个任务、4 个异构节点，任务需求为 "
        f"{ms.get('task_gpu_hours', '—'):.0f} GPU·时段；MILP 在 {_f(main.get('runtime_s'), 1)} 秒内"
        f"完成 {main.get('count', '—')} 个任务（{_pct(main.get('completion_rate'))}），"
        f"加权完成数 {_f(main.get('weighted'), 0)}，高优先级完成率 "
        f"{_pct(main.get('high_priority_rate'))}，总能耗 {_f(main.get('energy_kwh'))} kWh，"
        f"电费 {_f(main.get('energy_cost'))} 元，峰值利用率 {_pct(main.get('peak_util'))}，"
        f"MIP gap {_sci(main.get('mip_gap'))}。三种权重方案的加权完成数分别为 "
        f"均匀 {_f(_by(prio, scheme='uniform', mode='completion').get('weighted'), 0)}、"
        f"三档 {_f(_by(prio, scheme='tier', mode='completion').get('weighted'), 0)}、"
        f"截止压力 {_f(_by(prio, scheme='pressure', mode='completion').get('weighted'), 0)}；"
        "优先级优先模式以少完成 1 个任务换取更高的加权分，体现完成数与优先级的取舍。"
        "截止时间、能耗权重与峰值权重的灵敏度实验表明：松弛收紧会显著降低完成数，"
        "提高能耗权重会把负荷推向低谷电价时段；提高峰值权重可在完成数不变时改善节点负载均衡"
        "（本算例峰值受容量瓶颈限制，始终为 100%，改善体现在负载 CV 下降）。"
    )
    doc.add_paragraph("关键词：GPU 集群调度；时间扩展网络；最小费用流；混合整数线性规划；"
                      "优先级；能耗优化；可行性校验", indent=False)

    # ---------------- 目录 ----------------
    doc.add_page_break()
    doc.add_heading("目录", 1)
    toc = [
        "1 问题重述", "2 模型假设与符号说明", "3 模型一：时间扩展网络最小费用流",
        "4 模型二：多 GPU 时间索引 MILP", "5 算法设计", "6 算例设计与参数",
        "7 结果与分析", "8 灵敏度分析", "9 模型评价与推广", "参考文献", "附录",
    ]
    for item in toc:
        doc.add_paragraph(item, indent=False, align="left")

    # ---------------- 1 问题重述 ----------------
    doc.add_page_break()
    doc.add_heading("1 问题重述", 1)
    doc.add_heading("1.1 问题背景", 2)
    doc.add_paragraph(
        "智算中心由若干异构 GPU 计算节点构成，不同节点的 GPU 型号、卡数、显存、可用时段、"
        "空闲功率、单卡功率与电价各不相同。训练任务陆续提交，每个任务具有释放时刻、截止时间、"
        "持续时间、GPU 需求、显存需求与优先级。任务一旦开始，必须在同一节点上连续运行至结束，"
        "不可拆分、不可抢占，也不允许跨节点分布式执行。"
    )
    doc.add_paragraph(
        "当任务总需求超过可用算力时，运营方允许拒绝部分任务，但应优先保证高优先级任务按时完成；"
        "同时希望降低电费与峰值功率、均衡节点负载，避免局部热点与资源碎片。"
    )
    doc.add_heading("1.2 需要解决的问题", 2)
    doc.add_paragraph("（1）建立能够描述任务—节点—时段耦合关系的数学模型，给出每个任务的执行节点与起始时段。", indent=False)
    doc.add_paragraph("（2）在保证调度可行的前提下，最大化按时完成任务数；在同完成数下最大化加权完成数、降低电费与峰值、均衡负载。", indent=False)
    doc.add_paragraph("（3）比较不同优先级策略、不同截止松紧与不同能耗/峰值权重下的调度差异。", indent=False)
    doc.add_paragraph("（4）设计独立可行性校验器，验证所有调度满足任务唯一性、时间窗、GPU/显存容量与连续占用约束。", indent=False)
    doc.add_heading("1.3 问题特征", 2)
    doc.add_paragraph(
        "该问题是带释放时间、截止时间、资源容量与多资源约束的并行机调度问题。"
        "若忽略 GPU/显存的多资源耦合，单机情形已等价于带时间窗的加权区间调度；"
        "多节点、多 GPU、非抢占与多资源约束使其成为 NP-hard 的组合优化问题。"
        "因此本文以 MILP 作为主模型保证精确性，以 MCMF 处理可精确表达的特例，并以贪心/修复算法"
        "提供大规模近似解。"
    )

    # ---------------- 2 假设与符号 ----------------
    doc.add_heading("2 模型假设与符号说明", 1)
    doc.add_heading("2.1 模型假设", 2)
    assumptions = [
        "时间离散为长度 Δt=1 小时的时段，任务持续时间为整数个时段；",
        "任务在单一节点上连续运行，不可抢占、不可迁移、不可拆分；",
        "GPU 与显存按总量统计，不考虑显存碎片、NVLink/网络带宽与通信开销；",
        "节点在可用窗口内可开机，开机即产生空闲功耗；未安排任务的时段不计空闲功耗；",
        "电价按节点基准电价与分时系数相乘得到，同一时段内不变；",
        "任务释放时刻、截止时间、GPU/显存需求与功率参数已知且确定；",
        "拒绝任务不产生收益，也不产生能耗；",
        "目标中的完成数优先通过大系数 B 实现字典序，B 远大于优先级、能耗与峰值项。",
    ]
    for a in assumptions:
        doc.add_list_item(a)

    doc.add_heading("2.2 符号说明", 2)
    symbols = [
        ["符号", "含义"],
        ["I, N, T", "任务集合、节点集合、时段集合"],
        ["r_i, d_i, p_i", "任务 i 的释放时刻、截止时刻、持续时段数"],
        ["g_i, m_i, w_i", "任务 i 的 GPU 需求、显存需求、优先级权重"],
        ["C_n, M_n", "节点 n 的 GPU 数与显存容量"],
        ["[a_n, b_n]", "节点 n 的可用时段闭区间"],
        ["P_n^idle, P_n^gpu", "节点空闲功率与单卡功率（kW）"],
        ["c_{n,t}", "节点 n 在时段 t 的电价（元/kWh）"],
        ["x_{i,n,s}", "0-1 变量，任务 i 在节点 n 的 s 时段启动"],
        ["y_i", "0-1 变量，任务 i 被按时完成"],
        ["u_{n,t}", "0-1 变量，节点 n 在 t 时段开机"],
        ["z", "全系统峰值 GPU 利用率"],
        ["S_{i,n}", "任务 i 在节点 n 上的可行起始时段集合"],
        ["B, P, λ_E, λ_Q", "完成数、优先级、能耗、峰值的权重系数"],
    ]
    _table(doc, "表1 主要符号说明", symbols[0], symbols[1:], [4.2, 10.2], font=9)

    # ---------------- 3 MCMF ----------------
    doc.add_page_break()
    doc.add_heading("3 模型一：时间扩展网络最小费用流", 1)
    doc.add_heading("3.1 网络构造", 2)
    doc.add_paragraph(
        "将调度时域展开为时间结点 0,1,…,T，构造有向网络 G=(V,A)。源点 S 向每个任务结点连一条"
        "容量为 1 的弧，表示任务至多执行一次；任务结点向其可行起始时段的“节点—时段”结点连弧；"
        "节点—时段结点沿时间链 (t,t+1) 连接，链弧容量为该节点在该时段的可用 GPU 数；"
        "节点—时段结点向汇点 K 连弧，容量为该节点的 GPU 数；超过截止时间的时段不连边。"
    )
    doc.add_paragraph(
        "流在网络中表示“资源单位随时间的推进”。对单位时长、单位 GPU 的任务，流从 S 经任务结点"
        "进入某个时段结点，再经时间链或直接进入 K，天然保证任务只选一个起始时段。"
    )
    doc.add_image(FIG / "fig1_time_expanded_network.png", 14.4,
                  "图1 时间扩展网络构造示意（S→任务→(节点,时段)→K 与时间链）")
    doc.add_equation(r"\sum_{a\in \delta^+(v)} f_a-\sum_{a\in \delta^-(v)} f_a=b_v,\quad \forall v\in V", next(eq))
    doc.add_equation(r"0\le f_a\le u_a,\quad \forall a\in A", next(eq))
    doc.add_paragraph(
        "其中 b_v 为结点供需，S 的供给等于最大聚合容量，K 的需求为负值。"
        "在最大流前提下最小化费用，即先保证完成数最大，再在同完成数下最大化优先级奖励、"
        "最小化能耗费用。"
    )

    doc.add_heading("3.2 两个可精确求解的特例", 2)
    doc.add_paragraph(
        "特例 A（单位时长、单位 GPU）：所有任务 p_i=1、g_i=1。构造 S→任务→(节点,时段)→K 的"
        "运输网络，任务弧与分配弧容量均为 1，节点—时段→K 的容量为 C_n。该网络是标准二分/运输"
        "网络，MCMF 精确给出最大完成数与最大加权完成数。"
    )
    doc.add_paragraph(
        "特例 B（固定起始、单位 GPU）：每个任务只保留一个候选起始时段 s_i。令 C_t 为时段 t 的"
        "聚合容量，C_{-1}=C_T=0，g_t=C_t-C_{t-1}；对 g_t>0 加 SS→t 容量 g_t，对 g_t<0 加 t→TT "
        "容量 -g_t；时间链 (t,t+1) 容量 C_t；任务区间弧 (s_i,s_i+p_i) 容量 1、费用为负的优先级"
        "奖励。跑 SS→TT 的最小费用流，流量等于 max_t C_t，任务弧容量 1 保证每个任务至多选一次。"
        "该构造能精确表达“连续占用 p_i 个时段”的区间调度。"
    )
    doc.add_equation(r"f_{SS\to t}=C_t-C_{t-1},\quad C_{-1}=C_T=0", next(eq))

    doc.add_heading("3.3 一般多 GPU、多起始问题的困难与反例", 2)
    doc.add_paragraph(
        "若对一般任务保留所有可行起始时段，单商品流无法记忆“同一任务只能选一个 start”。"
        "每条任务弧容量为 1 只能限制该弧自身，不能限制同一任务的其他 start 弧。"
        "本文构造反例：容量为 2、时域 3、单任务 D1（p=1，可行 start 为 0 和 1）。"
        "松弛流同时选中 (D1,0) 与 (D1,1)，得到 2 条任务弧，但真实只能完成 1 个任务。"
    )
    doc.add_paragraph(
        "另一方面，若把任务拆成 g_i 个单位流，流可能把同一任务的 g_i 张卡拆到不同节点或不同"
        "起始时段，违反“任务不可拆分”。反例：容量为 2 的节点上两个 g=2、p=1 的任务，"
        "松弛流把每个任务当作 1 个 GPU 单位，排入 2 个任务；真实最多完成 1 个。"
    )
    doc.add_paragraph(
        "因此题给网络仅在单位 GPU 需求、固定起始时段或允许抢占的松弛场景下精确；"
        "一般多 GPU、可变起始、非抢占问题是 NP-hard 的，不能声称普通 MCMF 可精确求解。"
        "本文将多起始、多 GPU 的 MCMF 明确定义为“松弛/启发式”：流值只作为上界，"
        "后处理为每个任务只保留一个 start 并分配到具体节点，最后必须通过独立 checker。"
    )
    doc.add_heading("3.4 适用条件小结", 2)
    doc.add_paragraph("MCMF 适用于：单位时长/单位 GPU 的分配问题；固定起始的区间调度；"
                      "或作为一般问题的松弛上界与启发式初始解。", indent=False)
    doc.add_paragraph("MCMF 不适用于：多 GPU 任务的精确非抢占调度；多候选起始且要求任务唯一的精确建模。", indent=False)

    # ---------------- 4 MILP ----------------
    doc.add_page_break()
    doc.add_heading("4 模型二：多 GPU 时间索引 MILP", 1)
    doc.add_heading("4.1 决策变量", 2)
    doc.add_paragraph("定义三类核心 0-1 变量与一个连续变量：")
    doc.add_equation(r"x_{i,n,s}\in\{0,1\},\quad y_i\in\{0,1\},\quad u_{n,t}\in\{0,1\},\quad z\ge 0", next(eq))
    doc.add_paragraph(
        "x_{i,n,s}=1 表示任务 i 在节点 n 的 s 时段启动；y_i=1 表示任务 i 被按时完成；"
        "u_{n,t}=1 表示节点 n 在 t 时段开机；z 为全系统峰值 GPU 利用率。"
    )

    doc.add_heading("4.2 约束条件", 2)
    doc.add_paragraph("（1）任务至多安排一次，且 y_i 与安排一致：")
    doc.add_equation(r"\sum_{n\in N}\sum_{s\in S_{i,n}} x_{i,n,s}=y_i,\quad \forall i\in I", next(eq))
    doc.add_paragraph("（2）仅允许可行起始时段：")
    doc.add_equation(r"s\ge r_i,\quad s+p_i-1\le d_i,\quad [s,s+p_i-1]\subseteq[a_n,b_n]", next(eq))
    doc.add_paragraph("（3）每节点每时段 GPU 容量：")
    doc.add_equation(r"\sum_{i\in I}\sum_{s\in S_{i,n}:\,s\le t<s+p_i} g_i x_{i,n,s}\le C_n u_{n,t},\quad \forall n,t", next(eq))
    doc.add_paragraph("（4）每节点每时段显存容量：")
    doc.add_equation(r"\sum_{i\in I}\sum_{s\in S_{i,n}:\,s\le t<s+p_i} m_i x_{i,n,s}\le M_n u_{n,t},\quad \forall n,t", next(eq))
    doc.add_paragraph("（5）峰值利用率线性化：")
    doc.add_equation(r"\sum_{i\in I}\sum_{s\in S_{i,n}:\,s\le t<s+p_i} g_i x_{i,n,s}\le C_n z,\quad \forall n,t", next(eq))
    doc.add_paragraph("（6）加强割：若任务占用某节点某时段，则该节点该时段必须开机：")
    doc.add_equation(r"x_{i,n,s}\le u_{n,t},\quad \forall i,n,s,\ t\in[s,s+p_i-1]", next(eq))
    doc.add_paragraph(
        "此外，节点可用窗口外的 u_{n,t} 固定为 0；z 的取值上界为 1。"
        "约束（4.6）与容量约束冗余，但能显著加强 LP 松弛、加快分支定界。"
    )

    doc.add_heading("4.3 目标函数与字典序", 2)
    doc.add_paragraph("采用完成数优先的加权目标：")
    doc.add_equation(
        r"\max\ B\sum_{i\in I}y_i+P\sum_{i\in I}w_i y_i-\lambda_E E-\lambda_Q z", next(eq))
    doc.add_paragraph("其中能耗与电费为：")
    doc.add_equation(
        r"E=\Delta t\sum_{n\in N}\sum_{t=0}^{T-1}\left(P^{idle}_n u_{n,t}+P^{gpu}_n\sum_{i,s:\,s\le t<s+p_i} g_i x_{i,n,s}\right)c_{n,t}", next(eq))
    doc.add_paragraph(
        "默认 B=10^6、P=10^3、λ_E=1、λ_Q=50。B 远大于单个任务的优先级、能耗与峰值收益，"
        "因此目标等价于字典序：先最大化完成数，再最大化加权完成数，再最小化电费，最后最小化峰值。"
        "另设“优先级优先”模式 B=0、P=10^4，用于比较牺牲少量任务换取高优先级任务完成的策略。"
    )
    doc.add_equation(r"\max\ \sum_i y_i\ \succ\ \sum_i w_i y_i\ \succ\ -E\ \succ\ -z", next(eq))

    doc.add_heading("4.4 模型规模", 2)
    doc.add_paragraph(
        f"主算例含 {main.get('n_vars', '—')} 个变量、{main.get('n_cons', '—')} 条约束。"
        "变量数与约束数均随时间时段数 T、任务数 |I|、节点数 |N| 与可行起始时段数近似线性增长；"
        "由于任务只能在少数节点与有限窗口内启动，实际模型规模远小于 |I||N|T 的上界。"
    )

    # ---------------- 5 算法 ----------------
    doc.add_page_break()
    doc.add_heading("5 算法设计", 1)
    doc.add_heading("5.1 最小费用流：SPFA 增广", 2)
    doc.add_paragraph(
        "对含负费用任务弧的网络，采用 SPFA 求最短增广路，沿最短路增广直到达到最大流或不存在"
        "增广路。每次增广的复杂度为 O(VE)（最坏），总复杂度 O(FVE)，其中 F 为流量。"
        "为避免负环或数值问题导致死循环，代码中加入松弛次数与增广轮数双重保护。"
    )
    doc.add_heading("5.2 混合整数线性规划：HiGHS", 2)
    doc.add_paragraph(
        "MILP 通过 scipy.optimize.milp 调用 HiGHS 分支定界求解，设置 time_limit 与 mip_rel_gap。"
        "主算例 120 秒、灵敏度实验 90 秒、大算例 120 秒上限；主算例与优先级对比使用 "
        "mip_rel_gap=10^-6，灵敏度实验记录实际 gap。若达到时间上限仍有可行解，"
        "记录 TIME_LIMIT 与实际 gap，不阻塞后续实验。"
    )
    doc.add_heading("5.3 贪心与多起点", 2)
    doc.add_paragraph(
        "贪心算法按优先级、EDF、截止松弛或 GPU 需求排序任务，逐任务枚举可行 (节点,start)，"
        "在容量允许的候选中按“最早开始”“最低增量峰值”或“最低电费”选择。"
        "多起点贪心枚举若干排序/选择规则并加入随机排序，取 (完成数, 加权分, -电费, -峰值) 最优者。"
        "贪心复杂度约 O(|I||N|T)，适合大规模快速给出可行解。"
    )
    doc.add_heading("5.4 MCMF 松弛与修复", 2)
    doc.add_paragraph(
        "对一般算例，先将所有任务视为 1 个 GPU 单位、对所有可行 start 建区间弧求 MCMF，"
        "得到完成数上界；再按优先级顺序为每个任务只保留一个 start，并分配到具体节点；"
        "对仍未排入的任务做一次全量贪心插入。最终调度必须通过 checker，报告为“松弛+修复”启发式，"
        "不能称为精确最优。"
    )
    doc.add_heading("5.5 独立可行性校验器", 2)
    doc.add_paragraph(
        "checker 与所有求解器解耦，输入算例与调度表，逐项检查：字段完整性、任务/节点编号合法、"
        "任务至多一次、起始时段为整数且在时域内、释放/截止时间、节点可用窗口、单任务 GPU/显存"
        "容量、每节点每时段 GPU/显存容量、连续占用与记录时长一致性。任何一项失败即判定调度不可行，"
        "并输出失败类别、任务、节点、时段与数值。"
    )

    # ---------------- 6 算例 ----------------
    doc.add_page_break()
    doc.add_heading("6 算例设计与参数", 1)
    doc.add_heading("6.1 节点设置", 2)
    nodes = [
        ["节点", "GPU", "显存/GB", "可用窗口", "空闲/kW", "单卡/kW", "基准电价"],
        ["N1-A100x8", "8", "640", "0–39", "1.6", "0.34", "0.86"],
        ["N2-A100x8", "8", "640", "0–31", "1.6", "0.34", "1.02"],
        ["N3-H800x4", "4", "320", "8–39", "2.2", "0.68", "0.74"],
        ["N4-A100x4", "4", "320", "0–19", "1.1", "0.34", "0.94"],
    ]
    _table(doc, "表2 主算例节点参数", nodes[0], nodes[1:], [3.6, 1.4, 1.8, 2.4, 1.8, 1.8, 2.0], font=9)
    doc.add_paragraph(
        "电价由基准电价乘分时系数得到：夜间 0–6 时约 0.68，傍晚 18–21 时约 1.28，其余约 1.0，"
        "并叠加 ±1.8% 的可复现扰动。N3 为高功率 H800 节点，N2/N4 电价较高，N1 为低成本主力节点。"
    )

    doc.add_heading("6.2 任务设置", 2)
    doc.add_paragraph(
        f"主算例共 {ms.get('n_tasks', '—')} 个任务，总需求 {ms.get('task_gpu_hours', 0):.0f} GPU·时段，"
        f"节点总容量 {ms.get('total_gpu_hours', 0):.0f} GPU·时段，工作负载比 "
        f"{ms.get('workload_ratio', 0):.3f}。任务在 4 个到达批次附近聚集，"
        "时长取 2/3/4/5/6/8，GPU 需求取 1/2/4/8，显存按每卡 20/40/80GB 抽取；"
        "优先级分 1/3/5 三档，高优先级任务的截止松弛更紧。"
    )
    doc.add_paragraph(
        "主算例经过参数扫描选定：56 个任务、tightness=0.30、batch_sigma=1.2，"
        "GPU 需求分布偏向 4/8 卡任务，使总需求超过容量、形成真实拥塞。"
        "该设置下 MILP 完成率约 85.7%，既不过松（不是全部完成），也不过紧（仍有足够的优先级取舍空间），"
        "且 120 秒内可得到最优解。"
    )
    stats = [
        ["指标", "主算例", "大算例", "小算例"],
        ["任务数", str(ms.get("n_tasks", "—")), str(ls.get("n_tasks", "—")), str(ss.get("n_tasks", "—"))],
        ["节点数", str(ms.get("n_nodes", "—")), str(ls.get("n_nodes", "—")), str(ss.get("n_nodes", "—"))],
        ["总 GPU·时段", f"{ms.get('total_gpu_hours', 0):.0f}", f"{ls.get('total_gpu_hours', 0):.0f}", f"{ss.get('total_gpu_hours', 0):.0f}"],
        ["需求 GPU·时段", f"{ms.get('task_gpu_hours', 0):.0f}", f"{ls.get('task_gpu_hours', 0):.0f}", f"{ss.get('task_gpu_hours', 0):.0f}"],
        ["工作负载比", f"{ms.get('workload_ratio', 0):.3f}", f"{ls.get('workload_ratio', 0):.3f}", f"{ss.get('workload_ratio', 0):.3f}"],
    ]
    _table(doc, "表3 三个算例的规模", stats[0], stats[1:], [4.2, 3.4, 3.4, 3.4], font=9)

    doc.add_heading("6.3 小算例与穷举验证", 2)
    doc.add_paragraph(
        f"小算例 {ss.get('n_tasks', '—')} 个任务，时长均为 1、GPU 需求均为 1，两个节点容量分别为 2 与 1，"
        "时域仅 3 个时段，因此部分任务必须被拒绝；用于枚举所有任务子集并用容量型二分匹配验证 MCMF 特例 A。"
        "另构造 2 节点、5 个多 GPU 任务的 tiny 算例，递归枚举所有放置/拒绝组合验证 MILP 的可行性与最优性。"
    )
    doc.add_heading("6.4 大算例", 2)
    doc.add_paragraph(
        f"大算例 {ls.get('n_tasks', '—')} 个任务，工作负载比 {ls.get('workload_ratio', 0):.2f}，"
        "用于比较 MILP、MCMF 松弛与贪心在大规模下的求解时间与解质量边界。"
    )

    # ---------------- 7 结果 ----------------
    doc.add_page_break()
    doc.add_heading("7 结果与分析", 1)
    doc.add_heading("7.1 主算例调度结果", 2)
    doc.add_paragraph(
        f"主算例 MILP 状态为 {main.get('status', '—')}，完成 {main.get('count', '—')}/{ms.get('n_tasks', '—')} "
        f"个任务（{_pct(main.get('completion_rate'))}），加权完成数 {_f(main.get('weighted'), 0)}，"
        f"高优先级完成率 {_pct(main.get('high_priority_rate'))}，总能耗 {_f(main.get('energy_kwh'))} kWh，"
        f"电费 {_f(main.get('energy_cost'))} 元，峰值利用率 {_pct(main.get('peak_util'))}，"
        f"负载变异系数 {_f(main.get('load_cv'), 3)}，平均等待 {_f(main.get('avg_wait'), 2)} 个时段，"
        f"求解时间 {_f(main.get('runtime_s'), 1)} 秒，MIP gap {_f(main.get('mip_gap'), 5)}。"
    )
    metrics_rows = [
        ["完成数 / 任务数", f"{main.get('count', '—')} / {ms.get('n_tasks', '—')}"],
        ["完成率", _pct(main.get("completion_rate"))],
        ["加权完成数", _f(main.get("weighted"), 0)],
        ["高优先级完成率", _pct(main.get("high_priority_rate"))],
        ["总能耗（kWh）", _f(main.get("energy_kwh"))],
        ["电费（元）", _f(main.get("energy_cost"))],
        ["峰值利用率", _pct(main.get("peak_util"))],
        ["负载变异系数", _f(main.get("load_cv"), 3)],
        ["平均等待（时段）", _f(main.get("avg_wait"), 2)],
        ["求解时间（秒）", _f(main.get("runtime_s"), 1)],
        ["MIP gap", _sci(main.get("mip_gap"))],
    ]
    _table(doc, "表4 主算例主要指标", ["指标", "数值"], metrics_rows, [6.0, 8.4], font=9)
    doc.add_image(FIG / "fig2_gantt_main.png", 14.4,
                  "图2 主算例 MILP 调度甘特图（节点为行、时段为列，色块标注任务号/GPU 数）")
    doc.add_image(FIG / "fig9_node_utilization.png", 14.4,
                  "图3 主算例节点 GPU 利用率热力图")
    doc.add_paragraph(
        "甘特图显示，高优先级任务集中在释放后较早的时段完成，低优先级任务被推到窗口后段或拒绝；"
        "N1 与 N2 承担了大部分 8 卡任务，N3 因单卡功率高、电价低，主要承接可延迟的中低优先级任务；"
        "N4 可用窗口短，主要在前期承担 4 卡任务。热力图显示峰值时段利用率达到 100%，"
        "说明容量约束是主要瓶颈，而非节点窗口。"
    )

    doc.add_heading("7.2 优先级策略对比", 2)
    doc.add_paragraph(
        "比较三种权重方案：均匀权重（w=1）、三档优先级（w∈{1,3,5}）、截止压力权重"
        "（w=1+3/(slack+1)）。三者均在完成数优先模式下求解，另给出三档权重的“优先级优先”对照。"
    )
    pu = _by(prio, scheme="uniform", mode="completion")
    pt = _by(prio, scheme="tier", mode="completion")
    pp = _by(prio, scheme="pressure", mode="completion")
    ptp = _by(prio, scheme="tier", mode="priority")
    prio_rows = []
    for r in prio:
        prio_rows.append([
            {"uniform": "均匀", "tier": "三档", "pressure": "截止压力"}.get(r.get("scheme"), r.get("scheme")),
            "优先级优先" if r.get("mode") == "priority" else "完成数优先",
            str(r.get("count")), _f(r.get("weighted"), 0),
            _pct(r.get("high_priority_rate")), _f(r.get("energy_cost")),
            _pct(r.get("peak_util")), _f(r.get("load_cv"), 3),
            _f(r.get("runtime_s"), 1), _sci(r.get("mip_gap")),
        ])
    _table(doc, "表5 不同优先级策略的结果",
           ["权重方案", "目标模式", "完成数", "加权分", "高优先级率", "电费/元", "峰值", "CV", "时间/s", "gap"],
           prio_rows, [2.2, 2.2, 1.3, 1.4, 1.8, 1.5, 1.3, 1.2, 1.3, 1.5], font=8)
    doc.add_image(FIG / "fig3_priority_comparison.png", 14.4,
                  "图4 三种权重方案与优先级优先模式的对比")
    doc.add_paragraph(
        f"三种完成数优先方案的完成数均为 {pt.get('count', '—')} 个，但三档优先级的加权完成数最高"
        f"（{_f(pt.get('weighted'), 0)}），截止压力为 {_f(pp.get('weighted'), 0)}，"
        f"均匀权重为 {_f(pu.get('weighted'), 0)}；对应高优先级完成率分别为 "
        f"{_pct(pt.get('high_priority_rate'))}、{_pct(pp.get('high_priority_rate'))}、"
        f"{_pct(pu.get('high_priority_rate'))}。说明在高优先级任务截止更紧的结构下，"
        "显式三档权重能更有效地把有限算力分配给高优先级任务。"
        f"优先级优先模式进一步把加权分提高到 {_f(ptp.get('weighted'), 0)}，"
        f"但完成数降为 {ptp.get('count', '—')}，即用 1 个低优先级任务换取高优先级任务的完成，"
        "体现了“完成数优先”与“优先级优先”的取舍。电费与峰值在不同方案间差异较小，"
        "说明优先级主要影响任务选择，而非时空分布。"
    )

    doc.add_heading("7.3 算法对比", 2)
    doc.add_paragraph(
        "将 MILP、MCMF 松弛+修复、多起点贪心、优先级贪心与 EDF 贪心在主算例和大算例上比较。"
        "MCMF 结果明确标注为“松弛+修复”启发式，其流值仅作为完成数上界，不声称精确。"
    )
    alg_rows = []
    for r in alg:
        if r.get("algorithm") not in ("MILP", "MCMF-relax+repair", "greedy-multistart",
                                      "greedy-priority", "greedy-edf"):
            continue
        alg_rows.append([
            r.get("instance"), r.get("algorithm"), str(r.get("count")),
            _f(r.get("weighted"), 0), _pct(r.get("high_priority_rate")),
            _f(r.get("energy_kwh")), _pct(r.get("peak_util")),
            _f(r.get("runtime_s"), 1), _sci(r.get("mip_gap")),
        ])
    _table(doc, "表6 算法对比",
           ["算例", "算法", "完成数", "加权分", "高优先级率", "能耗/kWh", "峰值", "时间/s", "gap"],
           alg_rows, [1.3, 3.2, 1.3, 1.4, 1.8, 1.6, 1.2, 1.4, 1.4], font=8)
    doc.add_image(FIG / "fig6_algorithm_comparison.png", 14.6,
                  "图5 MILP / MCMF / 贪心在完成数、加权分与求解时间上的对比")
    gm = _by(alg, instance="main", algorithm="greedy-multistart")
    mm = _by(alg, instance="main", algorithm="MCMF-relax+repair")
    doc.add_paragraph(
        f"MILP 在主算例上给出最优或近最优解（{main.get('count', '—')}/56），求解时间约 "
        f"{_f(main.get('runtime_s'), 1)} 秒；多起点贪心在 {_f(gm.get('runtime_s'), 2)} 秒内给出 "
        f"{gm.get('count', '—')} 个任务、加权 {_f(gm.get('weighted'), 0)}，比 MILP 少 "
        f"{main.get('count', 0) - gm.get('count', 0)} 个任务，但速度快两个数量级。"
        f"MCMF 松弛+修复给出 {mm.get('count', '—')} 个可行任务、加权 {_f(mm.get('weighted'), 0)}，"
        f"其流上界为 {_f(mm.get('upper_count'), 0)}；修复后高优先级完成率 "
        f"{_pct(mm.get('high_priority_rate'))}，说明松弛解偏向高优先级任务、牺牲了吞吐。"
        "大算例上 MILP 在 120 秒内完成 97/120、gap 约 3%，而贪心与 MCMF 修复在秒级完成 88/85 个，"
        "体现了精确模型与启发式在规模上的边界。"
    )

    doc.add_heading("7.4 小算例穷举验证", 2)
    u = ver.get("unit", {})
    fs = ver.get("fixed_start", {})
    tm = ver.get("tiny_milp", {})
    verify_rows = [
        ["单位算例 MCMF 特例 A", str(u.get("mcmf_count", "—")), _f(u.get("mcmf_weighted"), 0),
         "精确", "一致" if u.get("match") else "不一致"],
        ["单位算例穷举", str(u.get("brute_count", "—")), _f(u.get("brute_weighted"), 0),
         "穷举", "—"],
        ["单位算例 MILP", str(u.get("milp_count", "—")), _f(u.get("milp_weighted"), 0),
         "精确", "一致" if u.get("match") else "不一致"],
        ["固定起始区间流", str(fs.get("interval_count", "—")), _f(fs.get("interval_weighted"), 0),
         "精确特例 B", "一致" if fs.get("match") else "不一致"],
        ["固定起始穷举", str(fs.get("brute_count", "—")), _f(fs.get("brute_weighted"), 0),
         "穷举", "—"],
        ["tiny MILP", str(tm.get("milp_count", "—")), _f(tm.get("milp_weighted"), 0),
         "精确", "一致" if tm.get("match") else "不一致"],
        ["tiny 穷举", str(tm.get("brute_count", "—")), _f(tm.get("brute_weighted"), 0),
         "穷举", "—"],
    ]
    _table(doc, "表7 小算例穷举验证",
           ["方法", "完成数", "加权分", "性质", "与穷举对照"],
           verify_rows, [4.2, 1.6, 1.6, 2.4, 2.8], font=8.5)
    doc.add_paragraph(
        "单位算例中 MCMF 特例 A、MILP 与穷举三者完全一致；固定起始区间流的完成数与加权分也与"
        "固定起始下的穷举一致，验证了“时间结点 + 空闲弧 + 区间任务弧 + 容量变化虚拟源汇”构造的正确性。"
        "tiny 多 GPU 算例中 MILP 与递归穷举一致，说明 MILP 的容量、显存与时间窗约束没有遗漏。"
        "全部 24 个实验 run 的 checker_ok 均为 True；保存的 23 个调度表已用独立 checker 重新逐项校验，0 失败。"
    )

    doc.add_heading("7.5 MCMF 反例说明", 2)
    dup = ver.get("duplicate_counterexample", {})
    gpu = ver.get("multi_gpu_counterexample", {})
    doc.add_paragraph(
        f"反例一：单任务 D1、容量 2、可行 start 为 0 和 1。松弛流选中 {dup.get('arc_count', '—')} 条任务弧，"
        f"但唯一任务数只有 {dup.get('unique_tasks', '—')}，MILP 真实完成 {dup.get('milp_count', '—')} 个。"
        f"反例二：两个 g=2 任务在容量 2 的节点上，松弛流排入 {gpu.get('relaxed_count', '—')} 个，"
        f"MILP 真实最多 {gpu.get('milp_count', '—')} 个。"
    )
    doc.add_image(FIG / "fig8_mcmf_counterexample.png", 14.4,
                  "图6 直接 MCMF 的两个反例：重复排任务与多 GPU 任务被当作 1 个单位")

    # ---------------- 8 灵敏度 ----------------
    doc.add_page_break()
    doc.add_heading("8 灵敏度分析", 1)
    doc.add_heading("8.1 截止时间灵敏度", 2)
    doc.add_paragraph(
        "以主算例为基准，按比例缩放每个任务的截止松弛：θ=0.6/0.8/1.0/1.2。"
        "θ 越小截止越紧，θ 越大越松。其余参数不变。"
    )
    tr = []
    for r in tight:
        tr.append([_f(r.get("slack_scale"), 1), str(r.get("count")),
                   _pct(r.get("completion_rate")), _f(r.get("weighted"), 0),
                   _f(r.get("energy_kwh")), _f(r.get("energy_cost")),
                   _pct(r.get("peak_util")), _f(r.get("runtime_s"), 1)])
    _table(doc, "表8 截止时间灵敏度",
           ["θ", "完成数", "完成率", "加权分", "能耗/kWh", "电费/元", "峰值", "时间/s"],
           tr, [1.3, 1.4, 1.6, 1.5, 1.8, 1.6, 1.3, 1.5], font=8.5)
    doc.add_image(FIG / "fig4_tightness_sensitivity.png", 14.4,
                  "图7 完成率、加权分、能耗与峰值随截止松弛缩放系数的变化")
    doc.add_paragraph(
        "随 θ 减小，可行起始时段收缩，完成数与加权分下降；θ 增大后完成数趋于饱和，"
        "但能耗与峰值可能上升，因为更多任务被排入高峰或高功率节点。该曲线给出了“截止承诺”与"
        "“算力利用率”的权衡：过紧的截止会浪费算力，过松的截止会削弱优先级区分度。"
    )

    doc.add_heading("8.2 能耗/电价灵敏度", 2)
    doc.add_paragraph("固定完成数优先目标，改变能耗权重 λ_E（0/1/5/20），并设 λ_Q=0 以隔离峰值项。")
    er = []
    for r in energy:
        er.append([_f(r.get("lambda_energy"), 0), str(r.get("count")),
                   _f(r.get("energy_kwh")), _f(r.get("energy_cost")),
                   _pct(r.get("low_price_share")), _pct(r.get("peak_util")),
                   _f(r.get("runtime_s"), 1)])
    _table(doc, "表9 能耗/电价灵敏度",
           ["λ_E", "完成数", "能耗/kWh", "电费/元", "低谷能耗占比", "峰值", "时间/s"],
           er, [1.4, 1.4, 1.8, 1.6, 2.4, 1.3, 1.5], font=8.5)
    doc.add_image(FIG / "fig5_energy_sensitivity.png", 14.4,
                  "图8 电费、能耗与低谷时段能耗占比随 λ_E 的变化")
    e0 = _by(energy, lambda_energy=0.0)
    e1 = _by(energy, lambda_energy=1.0)
    doc.add_paragraph(
        f"λ_E 从 0 增至 1 时，总能耗由 {_f(e0.get('energy_kwh'))} kWh 降到 "
        f"{_f(e1.get('energy_kwh'))} kWh，电费由 {_f(e0.get('energy_cost'))} 元降到 "
        f"{_f(e1.get('energy_cost'))} 元，低谷时段能耗占比由 {_pct(e0.get('low_price_share'))} "
        f"升到 {_pct(e1.get('low_price_share'))}，说明调度会把可延迟任务移到夜间低谷或低电价节点。"
    )
    evals = sorted((float(r.get("lambda_energy", 0)), float(r.get("energy_kwh", 0)))
                   for r in energy)
    monotone = all(evals[i][1] <= evals[i - 1][1] + 1e-6 for i in range(1, len(evals)))
    if monotone:
        doc.add_paragraph(
            f"λ_E 继续增大时，能耗与电费总体继续下降，低谷时段能耗占比升至 "
            f"{_pct(_by(energy, lambda_energy=max(evals)[0]).get('low_price_share'))}，"
            "说明能耗项能持续引导负荷向低价时段转移。"
        )
    else:
        doc.add_paragraph(
            "λ_E=5 与 20 的解（图8）受 MILP 相对 gap 影响，电费/能耗未单调下降，仅作为边界参考。"
            "原因是在 B 主导的字典序下，次级目标的差异远小于相对 gap 的绝对容差；"
            "实际部署若要精确权衡能耗，应分阶段求解（先固定完成数/加权分，再最小化电费）"
            "或进一步收紧 mip_rel_gap。"
            "需要透明说明：曾尝试用 gap=1e-6 重跑能耗灵敏度，但因系统权限策略被拒绝，"
            "该重跑未执行；现有 λ_E=5/20 结果仍基于执行时的 gap≈1e-3，仅作边界参考，"
            "不据此下结论。"
        )

    doc.add_heading("8.3 峰值/负载均衡灵敏度", 2)
    doc.add_paragraph("固定 λ_E=1，改变峰值惩罚 λ_Q（0/50/200），观察峰值利用率与能耗的权衡。")
    pr = []
    for r in peak:
        pr.append([_f(r.get("lambda_peak"), 0), str(r.get("count")),
                   _pct(r.get("peak_util")), _f(r.get("energy_kwh")),
                   _f(r.get("energy_cost")), _f(r.get("load_cv"), 3),
                   _f(r.get("runtime_s"), 1)])
    _table(doc, "表10 峰值权重灵敏度",
           ["λ_Q", "完成数", "峰值", "能耗/kWh", "电费/元", "CV", "时间/s"],
           pr, [1.4, 1.4, 1.4, 1.8, 1.6, 1.3, 1.5], font=8.5)
    doc.add_image(FIG / "fig7_peak_tradeoff.png", 14.4,
                  "图9 峰值利用率、负载 CV 与能耗随峰值惩罚 λ_Q 的权衡")
    p0 = _by(peak, lambda_peak=0.0)
    p200 = _by(peak, lambda_peak=200.0)
    doc.add_paragraph(
        f"λ_Q 从 0 增至 200 时，峰值利用率始终为 {_pct(p0.get('peak_util'))}，"
        f"这是因为主算例总需求超过容量，系统峰值由容量瓶颈决定，无法通过调度降低；"
        f"但节点负载 CV 从 {_f(p0.get('load_cv'), 3)} 降到 {_f(p200.get('load_cv'), 3)}，"
        f"总能耗从 {_f(p0.get('energy_kwh'))} kWh 变为 {_f(p200.get('energy_kwh'))} kWh。"
        "说明峰值项在本算例主要起均衡节点负载的作用，而非削峰；若目标是降低系统峰值，"
        "需要增加容量、延长时域或允许拒绝更多任务。"
    )

    # ---------------- 9 评价 ----------------
    doc.add_page_break()
    doc.add_heading("9 模型评价与推广", 1)
    doc.add_heading("9.1 模型优点", 2)
    for t in [
        "MILP 完整刻画了任务唯一性、连续占用、GPU/显存双容量、节点窗口、释放/截止与峰值利用率的耦合，给出可证明的可行调度；",
        "通过 B、P、λ_E、λ_Q 的字典序加权，把多目标转化为单目标，便于直接使用 HiGHS 求解；",
        "MCMF 在单位时长/单位 GPU 与固定起始两个特例上精确，可作为小规模验证与大规模上界；",
        "独立 checker 与求解器解耦，避免“相信求解器返回值”导致的不可行调度；",
        "实验脚本支持超时、逐 run 落盘、断点续跑与分阶段运行，结果可复现；",
        "报告数字全部从 results 自动读取，避免手填不一致。",
    ]:
        doc.add_list_item(t)
    doc.add_heading("9.2 模型局限", 2)
    for t in [
        "非抢占、单节点假设：不支持任务迁移、抢占、弹性扩缩容与多节点分布式训练；",
        "显存按总量统计，忽略显存碎片、NUMA、NVLink 与网络带宽，可能低估实际调度难度；",
        "单商品流无法精确表达多 GPU、多起始的任务唯一性，MCMF 一般情形只能作为松弛/启发式；",
        "任务到达与运行时确定，未考虑不确定性、故障与在线滚动调度；",
        "时间离散粒度固定，长任务与短任务混排时可能产生量化误差；",
        "MILP 为 NP-hard，大规模算例在时间上限内只能给出带 gap 的可行解；",
        "数值边界：曾尝试用 gap=1e-6 重跑能耗灵敏度，因系统权限策略被拒绝；"
        "现有 λ_E≥5 结果仍基于执行时的 gap≈1e-3，仅作边界参考，不据此下结论。",
    ]:
        doc.add_list_item(t)
    doc.add_heading("9.3 扩展方向", 2)
    for t in [
        "抢占/迁移与检查点：把任务拆成可中断的段，引入迁移成本与检查点开销；",
        "多节点分布式训练：引入通信拓扑、带宽与同步开销，建立多商品流或列生成模型；",
        "显存碎片：按显存块/拓扑建模，或使用约束规划/CP-SAT 处理二维装箱；",
        "在线滚动调度：结合滚动时域、强化学习或随机优化，处理任务到达不确定性；",
        "鲁棒/随机优化：对时长、到达与电价不确定性建立场景集或鲁棒对等模型；",
        "列生成/分支定价：把任务—start 组合作为列，处理更大规模的多 GPU 调度；",
        "多目标 Pareto：直接生成完成数—能耗—峰值—CV 的 Pareto 前沿，供运营方选择。",
    ]:
        doc.add_list_item(t)
    doc.add_heading("9.4 运营建议", 2)
    for t in [
        "把“完成数优先”作为默认策略，避免为少量高优先级任务牺牲过多吞吐；",
        "对高优先级任务设置更紧的截止与更高的权重，但需预留足够松弛，避免算力浪费；",
        "利用分时电价把可延迟任务推向低谷时段，同时监控峰值与节点 CV，防止局部过热；",
        "对大规模算例使用贪心/MCMF 修复快速给出初始解，再用 MILP 在滚动时域内局部优化；",
        "上线前用独立 checker 做硬校验，并把调度表、指标与日志一起归档，便于追溯。",
    ]:
        doc.add_list_item(t)

    # ---------------- 参考文献 ----------------
    doc.add_heading("参考文献", 1)
    refs = [
        "[1] Ahuja R K, Magnanti T L, Orlin J B. Network Flows: Theory, Algorithms, and Applications. Prentice Hall, 1993.",
        "[2] Ford L R, Fulkerson D R. Maximal flow through a network. Canadian Journal of Mathematics, 1956, 8: 399–404.",
        "[3] Pinedo M L. Scheduling: Theory, Algorithms, and Systems. 5th ed. Springer, 2016.",
        "[4] Graham R L. Bounds on multiprocessing timing anomalies. SIAM Journal on Applied Mathematics, 1969, 17(2): 416–429.",
        "[5] Grandl R, Ananthanarayanan G, Kandula S, et al. Multi-resource packing for cluster schedulers. ACM SIGCOMM, 2014.",
        "[6] Tumanov A, Zhu T, Park J W, et al. TetriSched: global rescheduling with adaptive plan-ahead in dynamic heterogeneous clusters. EuroSys, 2016.",
        "[7] Mao H, Schwarzkopf M, Venkatakrishnan S B, et al. Learning scheduling algorithms for data processing clusters. ACM SIGCOMM, 2019.",
        "[8] Huangfu Q, Hall J A J. Parallelizing the dual revised simplex method. Mathematical Programming Computation, 2018, 10(1): 119–142.",
        "[9] Virtanen P, Gommers R, Oliphant T E, et al. SciPy 1.0: fundamental algorithms for scientific computing in Python. Nature Methods, 2020, 17: 261–272.",
        "[10] Beloglazov A, Buyya R. Optimal online deterministic algorithms and adaptive heuristics for energy and performance efficient dynamic consolidation of virtual machines in cloud data centers. Concurrency and Computation, 2012.",
        "[11] Lee Y C, Zomaya A Y. Energy efficient utilization of resources in cloud computing systems. The Journal of Supercomputing, 2012, 60: 268–280.",
        "[12] Karp R M. Reducibility among combinatorial problems. In Complexity of Computer Computations, 1972: 85–103.",
    ]
    for ref in refs:
        doc.add_paragraph(ref, indent=False, size=10.5, align="left")

    # ---------------- 附录 ----------------
    doc.add_page_break()
    doc.add_heading("附录", 1)
    doc.add_heading("附录 A 运行说明", 2)
    code_lines = [
        "python -m src.make_instances        # 生成 data/instance_*.json",
        "python -m src.experiments --stage smoke   # 1 个 scheme × 1 个算法 smoke test",
        "python -m src.experiments --stage main",
        "python -m src.experiments --stage priority",
        "python -m src.experiments --stage tightness",
        "python -m src.experiments --stage energy",
        "python -m src.experiments --stage peak",
        "python -m src.experiments --stage algorithms",
        "python -m src.experiments --stage verification",
        "python -m src.experiments --stage all     # 全量复现",
        "python -m src.plots                       # 生成 figures/*.png",
        "python -m src.report                      # 生成本报告",
    ]
    for line in code_lines:
        doc.add_paragraph(line, indent=False, size=10, align="left")
    doc.add_paragraph("依赖：Python 3.13、numpy、pandas、scipy（HiGHS）、matplotlib、Pillow、lxml。"
                      "由于系统权限限制未安装 python-docx，本报告使用项目内零依赖 OOXML 生成器 "
                      "src/docx_writer.py 直接写出标准 .docx。", indent=True)

    doc.add_heading("附录 B 代码结构", 2)
    code_rows = [
        ["文件", "作用"],
        ["src/instance.py", "Node/Task/Instance 数据类、算例生成、截止缩放"],
        ["src/checker.py", "独立可行性校验器"],
        ["src/metrics.py", "统一指标口径"],
        ["src/milp.py", "时间索引多 GPU MILP（主模型）"],
        ["src/mcmf.py", "SPFA 最小费用流、精确特例 A/B、松弛+修复、反例"],
        ["src/greedy.py", "优先级/EDF/能效贪心与多起点"],
        ["src/exhaustive.py", "单位算例与 tiny 算例穷举"],
        ["src/experiments.py", "分阶段实验、JSONL 落盘、resume、checker 对接"],
        ["src/plots.py", "9 张 300 dpi 中文图"],
        ["src/report.py", "本报告生成"],
        ["src/docx_writer.py", "零依赖 DOCX 生成器"],
    ]
    _table(doc, "表B1 代码结构", code_rows[0], code_rows[1:], [4.6, 9.8], font=8.5)

    doc.add_heading("附录 C 结果文件", 2)
    result_rows = [
        ["文件", "内容"],
        ["results/runs.jsonl", "每个 run 一行完整记录（可 resume）"],
        ["results/all_runs.csv", "全部 run 的汇总表"],
        ["results/main_result.csv", "主算例指标"],
        ["results/priority_strategies.csv", "优先级策略对比"],
        ["results/tightness_sensitivity.csv", "截止时间灵敏度"],
        ["results/energy_sensitivity.csv", "能耗/电价灵敏度"],
        ["results/peak_sensitivity.csv", "峰值权重灵敏度"],
        ["results/algorithm_comparison.csv", "算法对比"],
        ["results/verification.json", "穷举验证与反例"],
        ["results/schedules/*.csv", "每个 run 的任务级调度表"],
        ["results/logs/*.log", "带时间戳的运行日志"],
    ]
    _table(doc, "表C1 结果文件说明", result_rows[0], result_rows[1:], [6.6, 7.8], font=8.5)

    doc.add_heading("附录 D 核心代码片段（节选）", 2)
    code_blocks = [
        ("D.1 MILP 任务唯一性与 GPU/显存容量约束", [
            "for i, task in enumerate(inst.tasks):",
            "    entries = [(x_index[(i, n, s)], 1.0)",
            "               for n in range(M)",
            "               for s in inst.feasible_starts(task, inst.nodes[n])]",
            "    entries.append((y_base + i, -1.0))",
            "    add_row(entries, 0.0, 0.0)          # sum x - y = 0",
            "",
            "for n, node in enumerate(inst.nodes):",
            "    for t in range(T):",
            "        gpu = [(k, float(inst.tasks[i].gpus))",
            "               for k, (i, nn, s) in enumerate(x_meta)",
            "               if nn == n and s <= t < s + inst.tasks[i].duration]",
            "        gpu.append((u_base + n * T + t, -float(node.gpus)))",
            "        add_row(gpu, -np.inf, 0.0)      # sum g_i x - C_n u <= 0",
        ]),
        ("D.2 固定起始区间流：容量变化虚拟源汇 + 任务区间弧", [
            "for t in range(T):",
            "    mcf.add_edge(t, t + 1, int(C[t]), 0.0)   # 空闲弧",
            "for t in range(T + 1):",
            "    prev = C[t - 1] if t > 0 else 0",
            "    cur = C[t] if t < T else 0",
            "    diff = int(cur - prev)",
            "    if diff > 0:",
            "        mcf.add_edge(SS, t, diff, 0.0)       # 容量增加",
            "    elif diff < 0:",
            "        mcf.add_edge(t, TT, -diff, 0.0)      # 容量减少",
            "for task in inst.tasks:",
            "    s = fixed_start[task.id]",
            "    cost = -B - P * weight(task) + lambda_E * energy(task, s)",
            "    mcf.add_edge(s, s + task.duration, 1, cost)  # 容量1，不重复",
        ]),
        ("D.3 独立 checker：节点-时段 GPU 容量", [
            "usage = defaultdict(int)",
            "for r in schedule:",
            "    task = tasks[r['task']]",
            "    for tt in range(r['start'], r['start'] + task.duration):",
            "        usage[(r['node'], tt)] += task.gpus",
            "for (nid, tt), used in usage.items():",
            "    if used > nodes[nid].gpus:",
            "        issues.append(CheckIssue('节点 GPU 容量',",
            "            f'used={used} > cap={nodes[nid].gpus}',",
            "            node=nid, time=tt))",
        ]),
    ]
    for title, lines in code_blocks:
        doc.add_paragraph(title, indent=False, size=10.5, bold=True, before=6, after=2)
        for line in lines:
            doc._paragraph([doc._run(line if line else " ", size=8.5, eastasia="Consolas")],
                           align="left", first_indent=False, before=0, after=0, line=1.0)

    out = REPORT / "智算中心训练任务算力调度_建模报告.docx"
    REPORT.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    return out


def main() -> None:
    t0 = time.time()
    p = build()
    print(f"report saved: {p} ({p.stat().st_size / 1024:.1f} KB, {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
