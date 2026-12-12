"""生成报告所需图表（300 dpi，中文标注）。

图表：
1. 时间扩展网络示意图
2. 主算例甘特图
3. 优先级策略对比
4. 截止时间灵敏度
5. 电价/能耗灵敏度
6. 算法对比
7. 峰值惩罚权衡
8. MCMF 反例
9. 节点利用率热力图
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle, Circle
import numpy as np
import pandas as pd

from .instance import Instance

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIG = ROOT / "figures"

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DengXian", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["savefig.dpi"] = 300

COLORS = {1: "#4C78A8", 3: "#F58518", 5: "#D62728"}
TIER_NAME = {1: "优先级1", 3: "优先级3", 5: "优先级5"}


def _load_json(name: str):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def _load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / name, encoding="utf-8-sig")


def fig_network() -> Path:
    """时间扩展网络示意图：S→任务→(节点,时段)→K 与时间链。"""
    fig, ax = plt.subplots(figsize=(12, 6.6))
    ax.set_xlim(-0.4, 12.4)
    ax.set_ylim(-0.4, 5.3)
    ax.axis("off")

    # 任务与节点时段
    tasks = ["T1(p=2,g=2)", "T2(p=1,g=1)", "T3(p=2,g=4)"]
    task_y = [4.0, 2.7, 1.4]
    node_rows = {0: 4.05, 1: 1.75}
    node_names = {0: "节点N1", 1: "节点N2"}
    T = 5
    xs = {t: 3.2 + t * 1.55 for t in range(T)}

    # S
    ax.add_patch(Circle((0.15, 2.7), 0.26, color="#333333", zorder=5))
    ax.text(0.15, 2.7, "S", color="white", ha="center", va="center", fontsize=13, zorder=6)

    # task nodes
    for k, (name, y) in enumerate(zip(tasks, task_y)):
        ax.add_patch(Rectangle((1.35, y - 0.22), 0.95, 0.44, facecolor="#DCE9F7",
                               edgecolor="#4C78A8", lw=1.5, zorder=4))
        ax.text(1.825, y, name, ha="center", va="center", fontsize=9.5, zorder=5)
        ax.annotate("", xy=(1.35, y), xytext=(0.42, 2.7),
                    arrowprops=dict(arrowstyle="-|>", color="#666666", lw=1.2))

    # node-time slots and chains
    for n, y in node_rows.items():
        for t in range(T):
            ax.add_patch(Rectangle((xs[t] - 0.28, y - 0.17), 0.56, 0.34,
                                   facecolor="#EAF3E8" if n == 0 else "#FDF0E3",
                                   edgecolor="#5B8C5A" if n == 0 else "#C77C2B",
                                   lw=1.1, zorder=4))
            ax.text(xs[t], y, f"t{t}", ha="center", va="center", fontsize=8.5, zorder=5)
            if t < T - 1:
                ax.annotate("", xy=(xs[t + 1] - 0.28, y), xytext=(xs[t] + 0.28, y),
                            arrowprops=dict(arrowstyle="-|>", color="#888888",
                                            lw=1.0, linestyle="--"))
        ax.text(3.0, y - 0.42, f"{node_names[n]} 时间链", fontsize=9, color="#555555")

    # task -> slot edges (feasible starts)
    edges = [
        (0, 0, 0), (0, 0, 1), (0, 1, 2),
        (1, 0, 1), (1, 1, 1), (1, 1, 2),
        (2, 0, 0), (2, 0, 2),
    ]
    for ti, n, t in edges:
        ax.annotate("", xy=(xs[t], node_rows[n] + 0.18),
                    xytext=(2.3, task_y[ti] - 0.05),
                    arrowprops=dict(arrowstyle="-|>", color="#9E9E9E",
                                    lw=0.9, connectionstyle="arc3,rad=0.08"))

    # K
    Kx = xs[T - 1] + 1.05
    ax.add_patch(Circle((Kx, 2.9), 0.26, color="#333333", zorder=5))
    ax.text(Kx, 2.9, "K", color="white", ha="center", va="center", fontsize=13, zorder=6)
    for n, y in node_rows.items():
        ax.annotate("", xy=(Kx - 0.26, 2.9), xytext=(xs[T - 1] + 0.28, y),
                    arrowprops=dict(arrowstyle="-|>", color="#666666", lw=1.1,
                                    connectionstyle="arc3,rad=-0.12"))

    # 图注已在底部统一给出，避免图中出现孤立标签
    ax.text(0.0, 0.15,
            "弧容量：S→任务=1；任务→(节点,时段)=1；时间链=(t,t+1)上的空闲GPU数；(节点,时段)→K=该节点GPU数。\n"
            "超过截止时间的时段不连边；单商品流不能记忆任务已运行时长，故一般多GPU多起始问题只是松弛。",
            fontsize=9.2, color="#333333")
    ax.set_title("图1  时间扩展网络构造示意", fontsize=15, pad=8)
    path = FIG / "fig1_time_expanded_network.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _main_schedule_path() -> Path:
    p = RESULTS / "schedules" / "main_main_MILP_completion_tier.csv"
    if p.exists():
        return p
    cands = sorted((RESULTS / "schedules").glob("*MILP*completion*tier*.csv"))
    if not cands:
        raise FileNotFoundError("找不到主算例 MILP 调度表")
    return cands[0]


def fig_gantt() -> Path:
    inst = Instance.load(DATA / "instance_main.json")
    df = pd.read_csv(_main_schedule_path(), encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(13, 5.8))
    T = inst.horizon
    node_ids = [n.id for n in inst.nodes]

    for nidx, nid in enumerate(node_ids):
        rows = df[df["node"] == nid].sort_values(["start", "task"])
        lane_ends: list[int] = []
        for _, r in rows.iterrows():
            s = int(r["start"])
            e = s + int(r["duration"]) - 1
            lane = None
            for k, end in enumerate(lane_ends):
                if s > end:
                    lane = k
                    lane_ends[k] = e
                    break
            if lane is None:
                lane = len(lane_ends)
                lane_ends.append(e)
            y = nidx + (lane - (min(len(lane_ends), 6) - 1) / 2) * 0.115
            pr = int(r["priority"])
            ax.barh(y, r["duration"], left=s, height=0.095,
                    color=COLORS.get(pr, "#888888"), edgecolor="white", linewidth=0.6)
            if r["duration"] >= 2:
                ax.text(s + r["duration"] / 2, y, f"{r['task'][-2:]}/{int(r['gpus'])}G",
                        ha="center", va="center", fontsize=5.8, color="white")

    ax.set_yticks(range(len(node_ids)))
    ax.set_yticklabels([f"{n.id} ({n.gpus}卡)" for n in inst.nodes], fontsize=9)
    ax.set_xlabel("时段 t")
    ax.set_ylabel("计算节点")
    ax.set_xlim(0, T)
    ax.set_ylim(-0.6, len(node_ids) - 0.4)
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    handles = [Rectangle((0, 0), 1, 1, color=COLORS[p]) for p in (1, 3, 5)]
    ax.legend(handles, [TIER_NAME[p] for p in (1, 3, 5)],
              loc="upper right", ncol=3, fontsize=9, frameon=False)
    ax.set_title(f"图2  主算例 MILP 调度甘特图（完成 {len(df)}/{len(inst.tasks)} 个任务，标注 任务号/GPU数）",
                 fontsize=14)
    path = FIG / "fig2_gantt_main.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_priority() -> Path:
    df = _load_csv("priority_strategies.csv")
    schemes = ["uniform", "tier", "pressure"]
    scheme_cn = {"uniform": "均匀权重", "tier": "三档优先级", "pressure": "截止压力"}
    labels = [scheme_cn[s] for s in schemes] + ["三档优先级\n(优先级优先)"]
    metrics = [("count", "完成数"), ("weighted", "加权完成数"),
               ("high_priority_rate", "高优先级完成率"),
               ("energy_cost", "电费（元）")]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8))
    x = np.arange(4)
    for ax, (col, title) in zip(axes.flat, metrics):
        vals = []
        for s in schemes:
            row = df[(df["scheme"] == s) & (df["mode"] == "completion")]
            vals.append(float(row[col].iloc[0]) if len(row) else 0.0)
        row = df[(df["scheme"] == "tier") & (df["mode"] == "priority")]
        vals.append(float(row[col].iloc[0]) if len(row) else 0.0)
        colors = ["#4C78A8"] * 3 + ["#D62728"]
        ax.bar(x, vals, color=colors, alpha=0.88)
        for xi, v in zip(x, vals):
            ax.text(xi, v, f"{v:.3g}" if v < 2 else f"{v:.0f}",
                    ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", linestyle=":", alpha=0.4)
    from matplotlib.patches import Patch
    axes[0, 0].legend(handles=[Patch(color="#4C78A8", label="完成数优先"),
                               Patch(color="#D62728", label="优先级优先")],
                      fontsize=9, frameon=False)
    fig.suptitle("图3  三种权重方案的优先级策略对比", fontsize=15)
    path = FIG / "fig3_priority_comparison.png"
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_tightness() -> Path:
    df = _load_csv("tightness_sensitivity.csv").sort_values("slack_scale")
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    x = df["slack_scale"]
    specs = [("completion_rate", "完成率", "#4C78A8"),
             ("weighted", "加权完成数", "#F58518"),
             ("energy_kwh", "总能耗（kWh）", "#54A24B"),
             ("peak_util", "峰值利用率", "#D62728")]
    for ax, (col, label, color) in zip(axes.flat, specs):
        ax.plot(x, df[col], marker="o", color=color, lw=2)
        ax.set_xlabel("截止松弛缩放系数")
        ax.set_ylabel(label)
        ax.grid(linestyle=":", alpha=0.4)
        ax.axvline(1.0, color="#999999", linestyle="--", lw=1)
    fig.suptitle("图4  截止时间松紧灵敏度", fontsize=15)
    path = FIG / "fig4_tightness_sensitivity.png"
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_energy() -> Path:
    df = _load_csv("energy_sensitivity.csv").sort_values("lambda_energy")
    valid = df[df["lambda_energy"] <= 1.0]
    boundary = df[df["lambda_energy"] >= 5.0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    ax = axes[0]
    ax.plot(valid["lambda_energy"], valid["energy_cost"], marker="o",
            color="#D62728", lw=2, label="电费（有效区间）")
    ax.plot(boundary["lambda_energy"], boundary["energy_cost"], marker="o",
            ls="--", mfc="white", color="#D62728", label="电费（受 gap 影响）")
    ax.set_xlabel("能耗权重 λ_E")
    ax.set_ylabel("电费（元）", color="#D62728")
    ax.tick_params(axis="y", labelcolor="#D62728")
    ax2 = ax.twinx()
    ax2.plot(valid["lambda_energy"], valid["energy_kwh"], marker="s",
             color="#4C78A8", lw=2, label="能耗（有效区间）")
    ax2.plot(boundary["lambda_energy"], boundary["energy_kwh"], marker="s",
             ls="--", mfc="white", color="#4C78A8", label="能耗（受 gap 影响）")
    ax2.set_ylabel("总能耗（kWh）", color="#4C78A8")
    ax2.tick_params(axis="y", labelcolor="#4C78A8")
    ax.grid(linestyle=":", alpha=0.4)
    ax.set_title("电费与能耗随 λ_E 变化", fontsize=11)
    ax.legend(fontsize=7.5, loc="lower left", frameon=False)

    ax = axes[1]
    ax.plot(df["lambda_energy"], df["low_price_share"], marker="o", color="#54A24B", lw=2)
    ax.set_xlabel("能耗权重 λ_E")
    ax.set_ylabel("低谷时段能耗占比")
    ax.set_ylim(0, 1.05)
    ax.grid(linestyle=":", alpha=0.4)
    ax.set_title("调度向低电价时段转移", fontsize=11)
    fig.text(0.5, 0.01,
             "注：λ_E≥5 的画为虚线空心点，其解受 MILP 相对 gap 影响，作为边界参考；λ_E=0→1 呈现单调的电费/能耗下降。",
             ha="center", fontsize=8.2, color="#666666")
    fig.suptitle("图5  能耗/电价灵敏度", fontsize=15)
    path = FIG / "fig5_energy_sensitivity.png"
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_algorithms() -> Path:
    df = _load_csv("algorithm_comparison.csv")
    algos = ["MILP", "MCMF-relax+repair", "greedy-multistart",
             "greedy-priority", "greedy-edf"]
    algo_cn = {
        "MILP": "MILP", "MCMF-relax+repair": "MCMF松弛+修复",
        "greedy-multistart": "多起点贪心", "greedy-priority": "贪心(优先级)",
        "greedy-edf": "贪心(EDF)",
    }
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    for ax, (col, title) in zip(axes, [("count", "完成数"), ("weighted", "加权完成数"),
                                       ("runtime_s", "求解时间（秒，对数轴）")]):
        x = np.arange(len(algos))
        width = 0.38
        for k, inst_name in enumerate(["main", "large"]):
            sub = df[df["instance"] == inst_name].set_index("algorithm")
            vals = [float(sub.loc[a, col]) if a in sub.index else 0.0 for a in algos]
            ax.bar(x + (k - 0.5) * width, vals, width,
                   label="主算例" if inst_name == "main" else "大算例",
                   color=["#4C78A8", "#F58518"][k], alpha=0.88)
        ax.set_xticks(x)
        ax.set_xticklabels([algo_cn[a] for a in algos], rotation=25, ha="right", fontsize=8.5)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", linestyle=":", alpha=0.4)
    if df["runtime_s"].min() > 0:
        axes[2].set_yscale("log")
        from matplotlib.ticker import FuncFormatter
        axes[2].yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))
    axes[0].legend(fontsize=9, frameon=False)
    fig.suptitle("图6  MILP / MCMF / 贪心算法对比", fontsize=15)
    path = FIG / "fig6_algorithm_comparison.png"
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_peak() -> Path:
    df = _load_csv("peak_sensitivity.csv").sort_values("lambda_peak")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    ax = axes[0]
    ax.plot(df["lambda_peak"], df["load_cv"], marker="o", color="#4C78A8", label="负载 CV")
    ax.set_xlabel("峰值惩罚 λ_Q")
    ax.set_ylabel("负载变异系数 CV", color="#4C78A8")
    ax.tick_params(axis="y", labelcolor="#4C78A8")
    ax2 = ax.twinx()
    ax2.plot(df["lambda_peak"], df["peak_util"], marker="s", color="#D62728", label="峰值利用率")
    ax2.set_ylabel("峰值利用率", color="#D62728")
    ax2.tick_params(axis="y", labelcolor="#D62728")
    ax2.set_ylim(0, 1.05)
    ax.grid(linestyle=":", alpha=0.4)
    ax.set_title("峰值利用率（容量瓶颈下为100%）与负载 CV", fontsize=10)
    ax = axes[1]
    ax.plot(df["lambda_peak"], df["energy_kwh"], marker="o", color="#54A24B")
    for _, r in df.iterrows():
        off = (-42, 6) if r["lambda_peak"] >= df["lambda_peak"].max() else (5, 5)
        ax.annotate(f"λ_Q={r['lambda_peak']:g}", (r["lambda_peak"], r["energy_kwh"]),
                    textcoords="offset points", xytext=off, fontsize=8.5)
    ax.set_xlabel("峰值惩罚 λ_Q")
    ax.set_ylabel("总能耗（kWh）")
    ax.grid(linestyle=":", alpha=0.4)
    ax.set_title("峰值惩罚对能耗的影响", fontsize=11)
    fig.suptitle("图7  负载均衡（峰值/CV）灵敏度", fontsize=15)
    path = FIG / "fig7_peak_tradeoff.png"
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_counterexample() -> Path:
    ver = _load_json("verification.json")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    ax = axes[0]
    ax.set_xlim(-0.3, 3.3)
    ax.set_ylim(-0.4, 2.4)
    ax.set_yticks([0.5, 1.5])
    ax.set_yticklabels(["GPU 资源", "任务弧"])
    ax.set_xticks([0.5, 1.5, 2.5])
    ax.set_xticklabels(["t=0", "t=1", "t=2"])
    for t in range(3):
        ax.add_patch(Rectangle((t + 0.1, 0.35), 0.8, 0.3, facecolor="#E8F0FA",
                               edgecolor="#4C78A8"))
        ax.text(t + 0.5, 0.5, "容量2", ha="center", va="center", fontsize=9)
    ax.annotate("", xy=(1.1, 1.25), xytext=(0.1, 1.25),
                arrowprops=dict(arrowstyle="-|>", color="#D62728", lw=2))
    ax.annotate("", xy=(2.1, 1.55), xytext=(1.1, 1.55),
                arrowprops=dict(arrowstyle="-|>", color="#D62728", lw=2))
    ax.text(1.55, 1.15, "同一任务 D1 在 start=0 与 start=1 各被选中一次",
            ha="center", fontsize=9, color="#D62728")
    ax.set_title(f"(a) 重复排任务：流选 {ver['duplicate_counterexample']['arc_count']} 条弧，"
                 f"真实任务数 1", fontsize=10)
    ax.axis("off")

    ax = axes[1]
    ax.set_xlim(-0.3, 3.3)
    ax.set_ylim(-0.4, 2.4)
    ax.set_yticks([0.5, 1.5])
    ax.set_yticklabels(["GPU 资源", "任务弧"])
    ax.set_xticks([0.5, 1.5, 2.5])
    ax.set_xticklabels(["t=0", "t=1", "t=2"])
    ax.add_patch(Rectangle((0.1, 0.35), 0.8, 0.3, facecolor="#E8F0FA", edgecolor="#4C78A8"))
    ax.text(0.5, 0.5, "容量2", ha="center", va="center", fontsize=9)
    ax.annotate("", xy=(1.1, 1.2), xytext=(0.1, 1.2),
                arrowprops=dict(arrowstyle="-|>", color="#54A24B", lw=2))
    ax.annotate("", xy=(1.1, 1.6), xytext=(0.1, 1.6),
                arrowprops=dict(arrowstyle="-|>", color="#54A24B", lw=2))
    ax.text(1.7, 1.4, f"松弛流排入 {ver['multi_gpu_counterexample']['relaxed_count']} 个\n"
                      f"MILP 真实最多 {ver['multi_gpu_counterexample']['milp_count']} 个",
            ha="center", fontsize=9, color="#333333")
    ax.set_title("(b) 多 GPU 任务被当作 1 个 GPU 单位", fontsize=10)
    ax.axis("off")

    fig.suptitle("图8  直接 MCMF 的两个反例", fontsize=15)
    path = FIG / "fig8_mcmf_counterexample.png"
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_heatmap() -> Path:
    inst = Instance.load(DATA / "instance_main.json")
    df = pd.read_csv(_main_schedule_path(), encoding="utf-8-sig")
    T = inst.horizon
    usage = np.zeros((len(inst.nodes), T))
    for _, r in df.iterrows():
        n = inst.node_index(r["node"])
        s = int(r["start"])
        usage[n, s:s + int(r["duration"])] += int(r["gpus"])
    util = usage / np.array([[n.gpus] for n in inst.nodes])

    fig, ax = plt.subplots(figsize=(13, 3.8))
    im = ax.imshow(util, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
    ax.set_yticks(range(len(inst.nodes)))
    ax.set_yticklabels([n.id for n in inst.nodes], fontsize=9)
    ax.set_xlabel("时段 t")
    ax.set_title("图9  主算例节点 GPU 利用率热力图", fontsize=14)
    fig.colorbar(im, ax=ax, label="GPU 利用率", fraction=0.025, pad=0.01)
    path = FIG / "fig9_node_utilization.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fns = [fig_network, fig_gantt, fig_priority, fig_tightness, fig_energy,
           fig_algorithms, fig_peak, fig_counterexample, fig_heatmap]
    for fn in fns:
        try:
            p = fn()
            print("saved", p, flush=True)
        except Exception as exc:  # 允许部分图在结果未齐时跳过
            print(f"[skip] {fn.__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
