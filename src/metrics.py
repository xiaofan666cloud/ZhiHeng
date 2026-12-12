"""统一的结果指标计算。

所有算法（MILP、MCMF、贪心）的调度都通过 checker 后，统一用本模块计算指标，
保证报告中同一指标的口径一致。
"""
from __future__ import annotations

import numpy as np

from .instance import Instance
from .checker import check_schedule


def compute_metrics(
    inst: Instance,
    schedule: list[dict],
    weights: dict[str, float] | None = None,
    dt_hours: float = 1.0,
) -> dict:
    """计算完成数、加权完成数、能耗、电费、峰值、CV、平均等待等指标。"""
    chk = check_schedule(inst, schedule)
    if not chk.ok:
        raise ValueError("调度未通过可行性校验，不能计算指标:\n" + chk.summary_text())

    T = inst.horizon
    M = len(inst.nodes)
    tasks = {t.id: t for t in inst.tasks}
    node_index = {n.id: k for k, n in enumerate(inst.nodes)}

    usage = np.zeros((M, T), dtype=int)
    mem_use = np.zeros((M, T), dtype=int)
    for r in schedule:
        t = tasks[r["task"]]
        n = node_index[r["node"]]
        s = int(r["start"])
        usage[n, s:s + t.duration] += t.gpus
        mem_use[n, s:s + t.duration] += t.memory_gb

    energy_kwh = 0.0
    energy_cost = 0.0
    node_on_hours = {n.id: 0 for n in inst.nodes}
    for n, nd in enumerate(inst.nodes):
        for tt in range(T):
            if usage[n, tt] > 0:
                power = nd.p_idle_kw + nd.p_gpu_kw * usage[n, tt]
                energy_kwh += dt_hours * power
                energy_cost += dt_hours * power * inst.price(nd, tt)
                node_on_hours[nd.id] += dt_hours

    peak_util = 0.0
    for n, nd in enumerate(inst.nodes):
        for tt in range(T):
            peak_util = max(peak_util, usage[n, tt] / nd.gpus)

    node_load = {}
    node_util = {}
    for n, nd in enumerate(inst.nodes):
        load = float(usage[n].sum()) * dt_hours
        cap = nd.gpus * nd.windows * dt_hours
        node_load[nd.id] = load
        node_util[nd.id] = load / cap if cap > 0 else 0.0
    util_vals = np.array(list(node_util.values()), dtype=float)
    load_cv = float(util_vals.std() / util_vals.mean()) if util_vals.mean() > 1e-12 else 0.0

    weights = weights or {t.id: float(t.priority) for t in inst.tasks}
    weighted = float(sum(weights.get(r["task"], 0.0) for r in schedule))
    high_total = [t for t in inst.tasks if t.tier == 3]
    high_done = [r for r in schedule if tasks[r["task"]].tier == 3]
    high_rate = len(high_done) / len(high_total) if high_total else 0.0

    waits = [int(r["start"]) - tasks[r["task"]].release for r in schedule]
    avg_wait = float(np.mean(waits)) if waits else 0.0
    max_wait = float(np.max(waits)) if waits else 0.0

    finish_times = [int(r["start"]) + tasks[r["task"]].duration - 1 for r in schedule]

    return {
        "valid": True,
        "count": len(schedule),
        "completion_rate": len(schedule) / len(inst.tasks),
        "weighted": weighted,
        "high_priority_rate": high_rate,
        "energy_kwh": float(energy_kwh),
        "energy_cost": float(energy_cost),
        "peak_util": float(peak_util),
        "load_cv": load_cv,
        "avg_wait": avg_wait,
        "max_wait": max_wait,
        "avg_finish_time": float(np.mean(finish_times)) if finish_times else 0.0,
        "node_load": node_load,
        "node_util": node_util,
        "node_on_hours": node_on_hours,
        "usage_matrix": usage.tolist(),
        "mem_matrix": mem_use.tolist(),
        "checker": chk.to_dict(),
    }


def clean_metrics(metrics: dict) -> dict:
    """去掉矩阵等大字段，保留可写入 CSV 的标量指标。"""
    keep = [
        "count", "completion_rate", "weighted", "high_priority_rate",
        "energy_kwh", "energy_cost", "peak_util", "load_cv",
        "avg_wait", "max_wait", "avg_finish_time",
        "runtime_s", "mip_gap", "status", "objective",
        "algo", "instance", "mode", "scheme",
    ]
    out = {}
    for k in keep:
        if k in metrics:
            out[k] = metrics[k]
    return out
