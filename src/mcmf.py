"""时间扩展网络上的最小费用流（MCMF）模型。

本模块严格区分三种用法，避免把松弛解误当作可行调度：

1. 精确特例 A（``solve_unit_assignment``）
   所有任务 duration=1、gpu=1。构造 S→任务→(节点,时段)→K 的运输网络，
   任务→时段弧容量 1，节点-时段→K 容量为该节点 GPU 数，MCMF 精确。

2. 精确特例 B（``solve_interval_fixed``）
   每个任务只允许一个固定起始时段、且 gpu=1。使用
   “时间结点 0..T + 空闲弧 (t,t+1) + 任务区间弧 (s,s+p) + 容量变化虚拟源汇”
   的区间流构造，任务弧容量 1，MCMF 精确。

3. 松弛/启发式（``solve_relaxation_and_repair``）
   对一般多 GPU、多候选起始时段问题，若把每个任务当作 1 个 GPU 单位、
   并对每个可行 start 都建一条区间弧，则同一任务可能被重复选择。
   该流值只能作为原问题的上界（松弛）；必须经过
   ``repair_to_schedule`` 后处理（每个任务只保留一个 start、再分配到具体节点），
   并用独立 checker 校验后，才能作为启发式可行解报告。

已知反例：
- ``demo_duplicate_task``：同一任务在两个 start 各建一条弧，流会同时选两条；
- ``demo_multi_gpu``：g=2 的任务被当作 1 个单位，两个 g=2 任务会被同时排入容量 2 的节点。

这些反例在报告“模型局限”一节中给出数值说明。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from collections import deque, defaultdict
from typing import Optional
import time

import numpy as np

from .instance import Instance, Task, Node
from .checker import assert_feasible
from .metrics import compute_metrics


@dataclass
class Edge:
    to: int
    rev: int
    cap: int
    cost: float
    original_cap: int = 0


class MinCostFlow:
    """SPFA 增广的最小费用流，可处理负费用边（网络初始无负环）。"""

    def __init__(self, n: int):
        self.n = n
        self.g: list[list[Edge]] = [[] for _ in range(n)]

    def add_edge(self, fr: int, to: int, cap: int, cost: float) -> int:
        fwd = Edge(to, len(self.g[to]), cap, cost, cap)
        rev = Edge(fr, len(self.g[fr]), 0, -cost, 0)
        self.g[fr].append(fwd)
        self.g[to].append(rev)
        return len(self.g[fr]) - 1

    def flow_on(self, fr: int, idx: int) -> int:
        e = self.g[fr][idx]
        return e.original_cap - e.cap

    def min_cost_flow(self, s: int, t: int,
                      maxf: Optional[int] = None) -> tuple[int, float]:
        if maxf is None:
            maxf = 10**18
        total_flow = 0
        total_cost = 0.0
        n = self.n
        INF = float("inf")
        aug_rounds = 0
        max_rounds = 100 * (n + 1) + 10

        while total_flow < maxf:
            aug_rounds += 1
            if aug_rounds > max_rounds:
                raise RuntimeError(f"MCMF 增广轮数超过保护上限 {max_rounds}，疑似负环或数值问题")
            dist = [INF] * n
            in_queue = [False] * n
            relax_count = [0] * n
            pv = [-1] * n
            pe = [-1] * n

            dist[s] = 0.0
            q = deque([s])
            in_queue[s] = True
            while q:
                v = q.popleft()
                in_queue[v] = False
                dv = dist[v]
                for ei, e in enumerate(self.g[v]):
                    if e.cap <= 0:
                        continue
                    nd = dv + e.cost
                    if nd < dist[e.to] - 1e-12:
                        dist[e.to] = nd
                        relax_count[e.to] += 1
                        if relax_count[e.to] > n:
                            raise RuntimeError("MCMF 检测到负费用环，已中止以避免死循环")
                        pv[e.to] = v
                        pe[e.to] = ei
                        if not in_queue[e.to]:
                            q.append(e.to)
                            in_queue[e.to] = True

            if dist[t] == INF:
                break

            # 用“可容许边”上的 BFS 重建一条简单最短路，避免零费用环导致前驱成环
            parent_v = [-1] * n
            parent_e = [-1] * n
            seen = [False] * n
            seen[s] = True
            dq = deque([s])
            while dq and not seen[t]:
                u = dq.popleft()
                du = dist[u]
                for ei, e in enumerate(self.g[u]):
                    if e.cap <= 0 or seen[e.to]:
                        continue
                    if abs(dist[e.to] - (du + e.cost)) <= 1e-5:
                        seen[e.to] = True
                        parent_v[e.to] = u
                        parent_e[e.to] = ei
                        dq.append(e.to)
            if not seen[t]:
                raise RuntimeError("MCMF 无法重建最短路（可容许边断链）")

            add = maxf - total_flow
            v = t
            while v != s:
                u = parent_v[v]
                add = min(add, self.g[u][parent_e[v]].cap)
                v = u
            if add <= 0:
                raise RuntimeError("MCMF 增广流量非正，已中止")
            v = t
            while v != s:
                u = parent_v[v]
                e = self.g[u][parent_e[v]]
                e.cap -= add
                self.g[v][e.rev].cap += add
                total_cost += add * e.cost
                v = u
            total_flow += add

        return total_flow, total_cost


@dataclass
class FlowResult:
    status: str
    schedule: list[dict]
    count: int
    weighted: float
    upper_count: float
    upper_weighted: float
    flow: int
    cost: float
    runtime_s: float
    metrics: dict = field(default_factory=dict)
    note: str = ""
    selected_arcs: list[tuple[str, int]] = field(default_factory=list)


def pooled_capacity(inst: Instance) -> list[int]:
    """每个时段聚合可用 GPU 数（用于聚合容量网络）。"""
    return [inst.gpu_capacity(t) for t in range(inst.horizon)]


def _weight(weights: dict[str, float] | None, task: Task) -> float:
    if weights is None:
        return float(task.priority)
    return float(weights.get(task.id, task.priority))


def _mean_energy_cost(inst: Instance, task: Task, start: int) -> float:
    vals = []
    for node in inst.nodes:
        if start in inst.feasible_starts(task, node):
            vals.append(inst.energy_cost(task, node, start))
    return float(np.mean(vals)) if vals else 0.0


# ---------------------------------------------------------------------------
# 精确特例 A：单位时长、单位 GPU 的分配流
# ---------------------------------------------------------------------------
def solve_unit_assignment(
    inst: Instance,
    weights: dict[str, float] | None = None,
    B: float = 1_000_000.0,
    P: float = 1_000.0,
    lambda_energy: float = 1.0,
) -> FlowResult:
    """仅对 duration=1、gpus=1 的任务精确。

    S→任务（容量 1）→可行 (节点,时段)（容量 1）→K（容量为节点 GPU 数）。
    """
    if any(t.duration != 1 or t.gpus != 1 for t in inst.tasks):
        raise ValueError("solve_unit_assignment 仅适用于 duration=1 且 gpus=1 的算例")

    t0 = time.perf_counter()
    N = len(inst.tasks)
    M = len(inst.nodes)
    T = inst.horizon
    slots: list[tuple[int, int]] = []
    slot_idx: dict[tuple[int, int], int] = {}
    for n, node in enumerate(inst.nodes):
        for tt in range(node.avail_start, node.avail_end + 1):
            slot_idx[(n, tt)] = len(slots)
            slots.append((n, tt))

    S = 0
    task_base = 1
    slot_base = task_base + N
    K = slot_base + len(slots)
    mcf = MinCostFlow(K + 1)

    for i, task in enumerate(inst.tasks):
        mcf.add_edge(S, task_base + i, 1, 0.0)

    edge_meta: list[tuple[int, int, int, int]] = []  # (edge idx, task i, node n, time t)
    for i, task in enumerate(inst.tasks):
        for n, node in enumerate(inst.nodes):
            for s in inst.feasible_starts(task, node):
                cost = (-B - P * _weight(weights, task)
                        + lambda_energy * inst.energy_cost(task, node, s))
                ei = mcf.add_edge(task_base + i, slot_base + slot_idx[(n, s)], 1, cost)
                edge_meta.append((ei, i, n, s))

    for n, node in enumerate(inst.nodes):
        for tt in range(node.avail_start, node.avail_end + 1):
            mcf.add_edge(slot_base + slot_idx[(n, tt)], K, node.gpus, 0.0)

    flow, cost = mcf.min_cost_flow(S, K, maxf=N)

    schedule = []
    for ei, i, n, s in edge_meta:
        if mcf.flow_on(task_base + i, ei) > 0:
            task = inst.tasks[i]
            node = inst.nodes[n]
            schedule.append({
                "task": task.id,
                "node": node.id,
                "start": s,
                "duration": task.duration,
                "gpus": task.gpus,
                "priority": task.priority,
                "tier": task.tier,
            })
    schedule.sort(key=lambda r: (r["start"], r["node"], r["task"]))
    assert_feasible(inst, schedule, "MCMF-unit")
    metrics = compute_metrics(inst, schedule, weights=weights)
    runtime = time.perf_counter() - t0

    return FlowResult(
        status="OPTIMAL",
        schedule=schedule,
        count=metrics["count"],
        weighted=metrics["weighted"],
        upper_count=flow,
        upper_weighted=metrics["weighted"],
        flow=flow,
        cost=cost,
        runtime_s=runtime,
        metrics=metrics,
        note="精确特例A：单位时长/单位GPU分配流",
    )


# ---------------------------------------------------------------------------
# 区间流：固定起始精确（单位 GPU）；多起始为松弛
# ---------------------------------------------------------------------------
def _build_interval_flow(
    inst: Instance,
    starts: dict[str, int] | None,
    capacity: list[int] | None,
    weights: dict[str, float] | None,
    B: float,
    P: float,
    lambda_energy: float,
    unit_only: bool = True,
):
    T = inst.horizon
    C = capacity if capacity is not None else pooled_capacity(inst)
    SS = T + 1
    TT = T + 2
    mcf = MinCostFlow(T + 3)

    for t in range(T):
        mcf.add_edge(t, t + 1, int(C[t]), 0.0)

    total_supply = 0
    for t in range(T + 1):
        prev = C[t - 1] if t > 0 else 0
        cur = C[t] if t < T else 0
        diff = int(cur - prev)
        if diff > 0:
            mcf.add_edge(SS, t, diff, 0.0)
            total_supply += diff
        elif diff < 0:
            mcf.add_edge(t, TT, -diff, 0.0)

    edge_meta: list[tuple[int, int, int, int]] = []  # (edge idx, task i, start, duration)
    for i, task in enumerate(inst.tasks):
        if unit_only and task.gpus != 1:
            continue
        if starts is not None:
            if task.id not in starts:
                continue
            cand = [int(starts[task.id])]
        else:
            cand = sorted({s for n, node in enumerate(inst.nodes)
                           for s in inst.feasible_starts(task, node)})
        for s in cand:
            if s < 0 or s + task.duration > T:
                continue
            energy = _mean_energy_cost(inst, task, s)
            cost = -B - P * _weight(weights, task) + lambda_energy * energy
            ei = mcf.add_edge(s, s + task.duration, 1, cost)
            edge_meta.append((ei, i, s, task.duration))

    return mcf, SS, TT, total_supply, edge_meta, C


def solve_interval_fixed(
    inst: Instance,
    starts: dict[str, int],
    weights: dict[str, float] | None = None,
    B: float = 1_000_000.0,
    P: float = 1_000.0,
    lambda_energy: float = 1.0,
    capacity: list[int] | None = None,
) -> FlowResult:
    """固定每个任务的起始时段，在聚合容量上求精确区间流（仅 gpu=1 任务）。

    容量变化通过虚拟源 SS/汇 TT 注入/抽出；任务弧容量 1，因此每个任务至多选一次。
    """
    t0 = time.perf_counter()
    # 仅保留 gpu=1 任务；gpu>1 任务无法用单商品区间流精确表达
    unit_tasks = [t for t in inst.tasks if t.gpus == 1]
    mcf, SS, TT, supply, edge_meta, C = _build_interval_flow(
        inst, starts, capacity, weights, B, P, lambda_energy, unit_only=True
    )
    flow, cost = mcf.min_cost_flow(SS, TT, maxf=supply)

    selected: list[tuple[str, int]] = []
    # 通过边尾节点与边索引回读流量：edge_meta 中记录了 start 作为尾节点
    for ei, i, s, _dur in edge_meta:
        if mcf.flow_on(s, ei) > 0:
            selected.append((inst.tasks[i].id, s))

    # 精确区间流只决定“哪些任务、哪个 start”；把任务分配到具体节点
    schedule, metrics = _assign_selected(inst, selected, weights, strict_starts=True)

    runtime = time.perf_counter() - t0
    weighted = metrics["weighted"] if metrics else 0.0
    return FlowResult(
        status="OPTIMAL",
        schedule=schedule,
        count=len(schedule),
        weighted=weighted,
        upper_count=float(sum(1 for _ in selected)),
        upper_weighted=float(sum(_weight(weights, inst.task_by_id(tid)) for tid, _ in selected)),
        flow=flow,
        cost=cost,
        runtime_s=runtime,
        metrics=metrics,
        note=f"精确特例B：固定起始区间流（unit 任务 {len(unit_tasks)} 个）",
        selected_arcs=selected,
    )


# ---------------------------------------------------------------------------
# 松弛 + 后处理启发式
# ---------------------------------------------------------------------------
def solve_relaxation_and_repair(
    inst: Instance,
    weights: dict[str, float] | None = None,
    B: float = 1_000_000.0,
    P: float = 1_000.0,
    lambda_energy: float = 1.0,
    capacity: list[int] | None = None,
) -> FlowResult:
    """一般算例的 MCMF 松弛 + 后处理启发式。

    - 流网络把所有任务视为 1 个 GPU 单位，并对每个可行 start 建弧 → 上界；
    - 后处理为每个任务只保留一个 start，并分配到具体节点；
    - 最终调度必须通过 checker。
    """
    t0 = time.perf_counter()
    mcf, SS, TT, supply, edge_meta, C = _build_interval_flow(
        inst, None, capacity, weights, B, P, lambda_energy, unit_only=False
    )
    flow, cost = mcf.min_cost_flow(SS, TT, maxf=supply)

    selected: list[tuple[str, int]] = []
    for ei, i, s, _dur in edge_meta:
        if mcf.flow_on(s, ei) > 0:
            selected.append((inst.tasks[i].id, s))

    # 上界：流中各弧的数量（可能含同一任务的多个 start）
    arc_count = len(selected)
    upper_count = float(min(arc_count, len(inst.tasks)))
    upper_weighted = float(sum(_weight(weights, inst.task_by_id(tid)) for tid, _ in selected))

    schedule, metrics = _assign_selected(inst, selected, weights)
    # 后处理可能仍有任务未排入，再尝试一次全量贪心填充
    schedule, metrics = _fill_rejected(inst, schedule, weights)

    runtime = time.perf_counter() - t0
    return FlowResult(
        status="RELAXATION",
        schedule=schedule,
        count=len(schedule),
        weighted=metrics["weighted"] if metrics else 0.0,
        upper_count=upper_count,
        upper_weighted=upper_weighted,
        flow=flow,
        cost=cost,
        runtime_s=runtime,
        metrics=metrics,
        note="MCMF 松弛（每任务视为1 GPU、所有start建弧）+ 后处理，非精确模型",
        selected_arcs=selected,
    )


def _assign_selected(
    inst: Instance,
    selected: list[tuple[str, int]],
    weights: dict[str, float] | None,
    strict_starts: bool = False,
) -> tuple[list[dict], dict | None]:
    """把 (task, start) 选择分配到具体节点，每任务只保留一个 start。

    strict_starts=True 时只允许流给出的 start（用于精确特例 B 的验证）；
    否则在失败时补充其他可行 start（用于启发式修复）。
    """
    by_task: dict[str, list[int]] = defaultdict(list)
    for tid, s in selected:
        if s not in by_task[tid]:
            by_task[tid].append(s)

    order = sorted(
        (inst.task_by_id(tid) for tid in by_task),
        key=lambda t: (-_weight(weights, t), t.deadline, -t.duration),
    )

    T = inst.horizon
    M = len(inst.nodes)
    usage = np.zeros((M, T), dtype=int)
    mem = np.zeros((M, T), dtype=int)
    schedule: list[dict] = []

    for task in order:
        chosen = None
        # 候选 start：精确模式只用流给出的 start；启发式模式补充全部可行 start
        if strict_starts:
            starts = list(dict.fromkeys(by_task[task.id]))
        else:
            starts = list(dict.fromkeys(by_task[task.id] + [
                s for n, nd in enumerate(inst.nodes) for s in inst.feasible_starts(task, nd)
            ]))
        best_score = None
        for s in starts:
            for n, node in enumerate(inst.nodes):
                if s not in inst.feasible_starts(task, node):
                    continue
                sl = slice(s, s + task.duration)
                if (usage[n, sl] + task.gpus > node.gpus).any():
                    continue
                if (mem[n, sl] + task.memory_gb > node.memory_gb).any():
                    continue
                projected_peak = max(
                    float((usage[n, s + k] + task.gpus) / node.gpus)
                    for k in range(task.duration)
                )
                cost = inst.energy_cost(task, node, s)
                score = (projected_peak, cost, s, n)
                if best_score is None or score < best_score:
                    best_score = score
                    chosen = (n, s)
        if chosen is None:
            continue
        n, s = chosen
        usage[n, s:s + task.duration] += task.gpus
        mem[n, s:s + task.duration] += task.memory_gb
        schedule.append({
            "task": task.id,
            "node": inst.nodes[n].id,
            "start": int(s),
            "duration": task.duration,
            "gpus": task.gpus,
            "priority": task.priority,
            "tier": task.tier,
        })

    schedule.sort(key=lambda r: (r["start"], r["node"], r["task"]))
    metrics = compute_metrics(inst, schedule, weights=weights) if schedule else None
    return schedule, metrics


def _fill_rejected(
    inst: Instance,
    schedule: list[dict],
    weights: dict[str, float] | None,
) -> tuple[list[dict], dict | None]:
    """对未排入任务做一次全量贪心插入（保持已排任务不动）。"""
    scheduled_ids = {r["task"] for r in schedule}
    rejected = [t for t in inst.tasks if t.id not in scheduled_ids]
    if not rejected:
        return schedule, compute_metrics(inst, schedule, weights=weights)

    T = inst.horizon
    M = len(inst.nodes)
    usage = np.zeros((M, T), dtype=int)
    mem = np.zeros((M, T), dtype=int)
    for r in schedule:
        t = inst.task_by_id(r["task"])
        n = inst.node_index(r["node"])
        s = int(r["start"])
        usage[n, s:s + t.duration] += t.gpus
        mem[n, s:s + t.duration] += t.memory_gb

    rejected.sort(key=lambda t: (-_weight(weights, t), t.deadline, -t.duration))
    for task in rejected:
        best = None
        for n, node in enumerate(inst.nodes):
            for s in inst.feasible_starts(task, node):
                sl = slice(s, s + task.duration)
                if (usage[n, sl] + task.gpus > node.gpus).any():
                    continue
                if (mem[n, sl] + task.memory_gb > node.memory_gb).any():
                    continue
                score = (max(float((usage[n, s + k] + task.gpus) / node.gpus)
                             for k in range(task.duration)),
                         inst.energy_cost(task, node, s), s, n)
                if best is None or score < best[0]:
                    best = (score, n, s)
        if best is None:
            continue
        _, n, s = best
        usage[n, s:s + task.duration] += task.gpus
        mem[n, s:s + task.duration] += task.memory_gb
        schedule.append({
            "task": task.id,
            "node": inst.nodes[n].id,
            "start": int(s),
            "duration": task.duration,
            "gpus": task.gpus,
            "priority": task.priority,
            "tier": task.tier,
        })

    schedule.sort(key=lambda r: (r["start"], r["node"], r["task"]))
    assert_feasible(inst, schedule, "MCMF-repair")
    return schedule, compute_metrics(inst, schedule, weights=weights)


# ---------------------------------------------------------------------------
# 反例构造
# ---------------------------------------------------------------------------
def demo_duplicate_task() -> tuple[Instance, list[tuple[str, int]]]:
    """同一任务在两个 start 各建一条弧，松弛流会同时选中两条。"""
    nodes = [Node("P", 2, 80, 0, 2, 1.0, 0.35, 0.9)]
    tasks = [Task("D1", 0, 1, 1, 1, 20, 5, 3)]
    inst = Instance("demo_dup", 3, nodes, tasks, [1.0, 1.0, 1.0], 0)
    mcf, SS, TT, supply, edge_meta, C = _build_interval_flow(
        inst, None, None, None, 1e6, 1e3, 0.0, unit_only=False
    )
    mcf.min_cost_flow(SS, TT, maxf=supply)
    selected = [(inst.tasks[i].id, s) for ei, i, s, _ in edge_meta
                if mcf.flow_on(s, ei) > 0]
    return inst, selected


def demo_multi_gpu() -> tuple[Instance, int]:
    """两个 g=2 任务在容量 2 的节点上：松弛流会排 2 个，真实最多 1 个。

    返回 (算例, 松弛流选中的任务数)；真实最优值需调用 MILP 得到（应为 1）。
    """
    nodes = [Node("P", 2, 160, 0, 0, 1.0, 0.35, 0.9)]
    tasks = [
        Task("G1", 0, 0, 1, 2, 80, 5, 3),
        Task("G2", 0, 0, 1, 2, 80, 5, 3),
    ]
    inst = Instance("demo_gpu", 1, nodes, tasks, [1.0], 0)
    mcf, SS, TT, supply, edge_meta, C = _build_interval_flow(
        inst, None, None, None, 1e6, 1e3, 0.0, unit_only=False
    )
    mcf.min_cost_flow(SS, TT, maxf=supply)
    selected = [(inst.tasks[i].id, s) for ei, i, s, _ in edge_meta
                if mcf.flow_on(s, ei) > 0]
    return inst, len(selected)
