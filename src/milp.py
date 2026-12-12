"""多 GPU、多节点、带释放/截止时间与优先级的精确 MILP 模型。

决策变量：
- x[i,n,s] ∈ {0,1}：任务 i 在节点 n 的 s 时段启动；
- y[i] ∈ {0,1}：任务 i 按时完成；
- u[n,t] ∈ {0,1}：节点 n 在 t 时段处于开机状态；
- z ≥ 0：全系统峰值利用率。

约束：
- 每个任务至多安排一次；
- 每节点每时段 GPU 卡数、显存容量；
- 节点可用窗口；
- 峰值利用率线性化。

目标（默认“完成数优先”的字典序加权）：
max  B·Σy + P·Σw_i y - λ_E·电费 - λ_Q·z
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Optional

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix

from .instance import Instance, Task
from .checker import assert_feasible
from .metrics import compute_metrics


@dataclass
class MilpResult:
    status: str
    objective: float
    count: int
    weighted: float
    energy_kwh: float
    energy_cost: float
    peak_util: float
    schedule: list[dict] = field(default_factory=list)
    node_load: dict = field(default_factory=dict)
    node_util: dict = field(default_factory=dict)
    load_cv: float = 0.0
    avg_wait: float = 0.0
    high_priority_rate: float = 0.0
    runtime_s: float = 0.0
    mip_gap: float = 0.0
    n_vars: int = 0
    n_cons: int = 0
    message: str = ""


def solve_milp(
    inst: Instance,
    weights: dict[str, float] | None = None,
    mode: str = "completion",
    B: Optional[float] = None,
    P: Optional[float] = None,
    lambda_energy: float = 1.0,
    lambda_peak: float = 50.0,
    dt_hours: float = 1.0,
    time_limit: Optional[float] = 120.0,
    mip_rel_gap: float = 1e-4,
    verbose: bool = False,
    add_u_cuts: bool = True,
) -> MilpResult:
    """求解时间索引 MILP。

    mode:
      - "completion"：完成数优先（B=1e6, P=1e3），同完成数下偏向高优先级；
      - "priority"  ：优先级优先（B=0, P=1e4），允许牺牲少量任务换取高优先级完成；
      - "custom"    ：由调用方显式给出 B、P。
    weights 可覆盖任务优先级，用于 4 种权重方案对比。
    """
    if mode == "completion":
        B = 1_000_000.0 if B is None else B
        P = 1_000.0 if P is None else P
    elif mode == "priority":
        B = 0.0 if B is None else B
        P = 10_000.0 if P is None else P
    elif mode == "custom":
        B = 0.0 if B is None else B
        P = 1.0 if P is None else P
    else:
        raise ValueError(f"unknown mode: {mode}")

    weights = weights or {t.id: float(t.priority) for t in inst.tasks}
    t_start = time.perf_counter()
    T = inst.horizon
    N = len(inst.tasks)
    M = len(inst.nodes)

    # ---------- 变量索引 ----------
    x_index: dict[tuple[int, int, int], int] = {}
    x_meta: list[tuple[int, int, int]] = []
    for i, task in enumerate(inst.tasks):
        for n, node in enumerate(inst.nodes):
            for s in inst.feasible_starts(task, node):
                x_index[(i, n, s)] = len(x_meta)
                x_meta.append((i, n, s))
    nx = len(x_meta)
    y_base = nx
    u_base = y_base + N
    z_idx = u_base + M * T
    n_vars = z_idx + 1

    c = np.zeros(n_vars)
    lb = np.zeros(n_vars)
    ub = np.ones(n_vars)
    integrality = np.ones(n_vars)
    integrality[z_idx] = 0

    # 目标系数
    for i, task in enumerate(inst.tasks):
        c[y_base + i] = -(B + P * float(weights.get(task.id, task.priority)))
    for k, (i, n, s) in enumerate(x_meta):
        task = inst.tasks[i]
        node = inst.nodes[n]
        e_cost = sum(
            dt_hours * node.p_gpu_kw * task.gpus * inst.price(node, t)
            for t in range(s, s + task.duration)
        )
        c[k] = lambda_energy * e_cost
    for n, node in enumerate(inst.nodes):
        for t in range(T):
            idx = u_base + n * T + t
            c[idx] = lambda_energy * dt_hours * node.p_idle_kw * inst.price(node, t)
            if not node.available(t):
                ub[idx] = 0.0
    c[z_idx] = lambda_peak

    # ---------- 约束 ----------
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    row_lb: list[float] = []
    row_ub: list[float] = []
    row_count = 0

    def add_row(entries: list[tuple[int, float]], lo: float, hi: float) -> None:
        nonlocal row_count
        for j, val in entries:
            if val != 0:
                rows.append(row_count)
                cols.append(j)
                data.append(val)
        row_lb.append(lo)
        row_ub.append(hi)
        row_count += 1

    # 1) 任务至多一次：sum x - y = 0
    for i, task in enumerate(inst.tasks):
        entries = [(x_index[(i, n, s)], 1.0)
                   for n in range(M)
                   for s in inst.feasible_starts(task, inst.nodes[n])]
        entries.append((y_base + i, -1.0))
        add_row(entries, 0.0, 0.0)

    # 2) 每节点每时段 GPU 与显存容量
    for n, node in enumerate(inst.nodes):
        for t in range(T):
            gpu_entries: list[tuple[int, float]] = []
            mem_entries: list[tuple[int, float]] = []
            for k, (i, nn, s) in enumerate(x_meta):
                if nn != n:
                    continue
                task = inst.tasks[i]
                if s <= t < s + task.duration:
                    gpu_entries.append((k, float(task.gpus)))
                    mem_entries.append((k, float(task.memory_gb)))
            u_idx = u_base + n * T + t
            gpu_entries.append((u_idx, -float(node.gpus)))
            mem_entries.append((u_idx, -float(node.memory_gb)))
            add_row(gpu_entries, -np.inf, 0.0)
            add_row(mem_entries, -np.inf, 0.0)

    # 3) 峰值利用率：usage[n,t] - C_n z <= 0
    for n, node in enumerate(inst.nodes):
        for t in range(T):
            entries: list[tuple[int, float]] = []
            for k, (i, nn, s) in enumerate(x_meta):
                if nn != n:
                    continue
                task = inst.tasks[i]
                if s <= t < s + task.duration:
                    entries.append((k, float(task.gpus)))
            entries.append((z_idx, -float(node.gpus)))
            add_row(entries, -np.inf, 0.0)

    # 4) 可选加强：x[i,n,s] <= u[n,t]，对任务覆盖的每个时段生效
    if add_u_cuts:
        for k, (i, n, s) in enumerate(x_meta):
            task = inst.tasks[i]
            for t in range(s, s + task.duration):
                u_idx = u_base + n * T + t
                add_row([(k, 1.0), (u_idx, -1.0)], -np.inf, 0.0)

    A = coo_matrix((data, (rows, cols)), shape=(row_count, n_vars)).tocsr()
    constraints = LinearConstraint(A, np.array(row_lb), np.array(row_ub))

    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=constraints,
        options={
            "disp": verbose,
            "time_limit": time_limit,
            "mip_rel_gap": mip_rel_gap,
        },
    )
    runtime = time.perf_counter() - t_start

    if res.x is None:
        return MilpResult(
            status=f"FAILED: {res.message}",
            objective=float("nan"), count=0, weighted=0.0,
            energy_kwh=0.0, energy_cost=0.0, peak_util=0.0,
            runtime_s=runtime, n_vars=n_vars, n_cons=row_count,
            message=str(res.message),
        )

    xval = res.x
    schedule: list[dict] = []
    for k, (i, n, s) in enumerate(x_meta):
        if xval[k] > 0.5:
            task = inst.tasks[i]
            node = inst.nodes[n]
            schedule.append({
                "task": task.id,
                "node": node.id,
                "node_idx": n,
                "start": s,
                "end": s + task.duration - 1,
                "duration": task.duration,
                "gpus": task.gpus,
                "memory_gb": task.memory_gb,
                "priority": task.priority,
                "tier": task.tier,
                "release": task.release,
                "deadline": task.deadline,
                "energy_kwh": task.gpus * task.duration * node.p_gpu_kw,
                "energy_cost": sum(
                    node.p_gpu_kw * task.gpus * inst.price(node, t)
                    for t in range(s, s + task.duration)
                ),
            })

    schedule.sort(key=lambda r: (r["start"], r["node"], r["task"]))
    assert_feasible(inst, schedule, "MILP")
    metrics = compute_metrics(inst, schedule, weights=weights, dt_hours=dt_hours)

    gap = getattr(res, "mip_gap", None)
    if gap is None:
        dual = getattr(res, "mip_dual_bound", None)
        if dual is not None and np.isfinite(dual) and abs(res.fun) > 1e-12:
            gap = abs(dual - res.fun) / abs(res.fun)
        else:
            gap = 0.0

    if res.status == 0:
        status = "OPTIMAL"
    elif res.x is not None:
        status = "TIME_LIMIT"
    else:
        status = "FAILED"

    return MilpResult(
        status=status,
        objective=float(res.fun),
        count=metrics["count"],
        weighted=metrics["weighted"],
        energy_kwh=metrics["energy_kwh"],
        energy_cost=metrics["energy_cost"],
        peak_util=metrics["peak_util"],
        schedule=schedule,
        node_load=metrics["node_load"],
        node_util=metrics["node_util"],
        load_cv=metrics["load_cv"],
        avg_wait=metrics["avg_wait"],
        high_priority_rate=metrics["high_priority_rate"],
        runtime_s=runtime,
        mip_gap=float(gap),
        n_vars=n_vars,
        n_cons=row_count,
        message=str(res.message),
    )
