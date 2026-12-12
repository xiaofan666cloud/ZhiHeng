"""小算例穷举验证。

- ``brute_force_unit``：单位时长/单位 GPU 算例，枚举任务子集并用容量型二分匹配
  判断可行性，得到精确的最大完成数与最大加权完成数，用于验证 MCMF 特例 A。
- ``brute_force_tiny``：多 GPU 小算例，递归枚举每个任务的（节点, start）或拒绝，
  逐时段检查 GPU/显存容量，用于验证 MILP 的可行性与最优性。
"""
from __future__ import annotations

from itertools import combinations
import time

import numpy as np

from .instance import Instance


def _matching_feasible(inst: Instance, subset: list[int]) -> dict[int, tuple[int, int]] | None:
    """单位时长、单位 GPU 任务的容量型二分匹配；返回 task_idx -> (node,start)。"""
    slots: list[tuple[int, int, int]] = []  # (node, t, capacity)
    for n, node in enumerate(inst.nodes):
        for t in range(node.avail_start, node.avail_end + 1):
            slots.append((n, t, node.gpus))
    slot_of = {(n, t): k for k, (n, t, _) in enumerate(slots)}

    feasible: dict[int, list[int]] = {}
    for i in subset:
        task = inst.tasks[i]
        opts = []
        for n, node in enumerate(inst.nodes):
            for s in inst.feasible_starts(task, node):
                opts.append(slot_of[(n, s)])
        feasible[i] = opts

    # 展开容量为多个副本，做标准 Kuhn 匹配
    copies: list[list[int]] = []
    copy_slot: list[int] = []
    for k, (_, _, cap) in enumerate(slots):
        for _ in range(cap):
            copies.append([])
            copy_slot.append(k)
    # 反向：slot -> copy ids
    slot_copies: dict[int, list[int]] = {}
    for ci, k in enumerate(copy_slot):
        slot_copies.setdefault(k, []).append(ci)

    match_copy = [-1] * len(copies)

    def dfs(i: int, seen: list[bool]) -> bool:
        for k in feasible[i]:
            for ci in slot_copies[k]:
                if seen[ci]:
                    continue
                seen[ci] = True
                if match_copy[ci] == -1 or dfs(match_copy[ci], seen):
                    match_copy[ci] = i
                    return True
        return False

    for i in subset:
        if not dfs(i, [False] * len(copies)):
            return None

    assign: dict[int, tuple[int, int]] = {}
    for ci, i in enumerate(match_copy):
        if i != -1:
            n, t, _ = slots[copy_slot[ci]]
            assign[i] = (n, t)
    return assign


def brute_force_unit(inst: Instance, weights: dict[str, float] | None = None) -> dict:
    """枚举所有任务子集，返回最大完成数与最大加权完成数（单位时长/GPU）。"""
    start = time.perf_counter()
    n = len(inst.tasks)
    if n > 14:
        raise ValueError("穷举仅适用于 <=14 个任务")

    weights = weights or {t.id: float(t.priority) for t in inst.tasks}
    best_count = -1
    best_weighted = -1.0
    best_subset: list[int] = []
    best_assign: dict[int, tuple[int, int]] = {}
    n_feasible_subsets = 0

    for size in range(n, -1, -1):
        for subset in combinations(range(n), size):
            assign = _matching_feasible(inst, list(subset))
            if assign is None:
                continue
            n_feasible_subsets += 1
            w = sum(weights[inst.tasks[i].id] for i in subset)
            if size > best_count or (size == best_count and w > best_weighted):
                best_count = size
                best_weighted = w
                best_subset = list(subset)
                best_assign = assign

    schedule = []
    for i in best_subset:
        n, s = best_assign[i]
        task = inst.tasks[i]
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
    return {
        "count": best_count,
        "weighted": best_weighted,
        "schedule": schedule,
        "feasible_subsets": n_feasible_subsets,
        "runtime_s": time.perf_counter() - start,
    }


def brute_force_tiny(inst: Instance, weights: dict[str, float] | None = None) -> dict:
    """递归枚举多 GPU 小算例的所有放置/拒绝组合，返回精确最大完成数与加权完成数。"""
    start = time.perf_counter()
    weights = weights or {t.id: float(t.priority) for t in inst.tasks}
    T = inst.horizon
    M = len(inst.nodes)
    n = len(inst.tasks)

    usage = np.zeros((M, T), dtype=int)
    mem = np.zeros((M, T), dtype=int)
    best = {"count": -1, "weighted": -1.0, "schedule": []}
    visited = 0

    options: list[list[tuple[int, int]]] = [
        inst.feasible_options(t) for t in inst.tasks
    ]

    def rec(i: int, chosen: list[tuple[int, int]]) -> None:
        nonlocal visited
        visited += 1
        if i == n:
            count = len(chosen)
            w = sum(weights[inst.tasks[j].id] for j, _ in chosen)
            if count > best["count"] or (count == best["count"] and w > best["weighted"]):
                best["count"] = count
                best["weighted"] = w
                best["schedule"] = list(chosen)
            return
        # 简单上界剪枝：即使剩余任务全部完成也超不过当前最优（加权需单独判断）
        remaining = n - i
        if len(chosen) + remaining < best["count"]:
            return
        task = inst.tasks[i]
        # 尝试安排
        for nidx, s in options[i]:
            nd = inst.nodes[nidx]
            sl = slice(s, s + task.duration)
            if (usage[nidx, sl] + task.gpus > nd.gpus).any():
                continue
            if (mem[nidx, sl] + task.memory_gb > nd.memory_gb).any():
                continue
            usage[nidx, sl] += task.gpus
            mem[nidx, sl] += task.memory_gb
            chosen.append((i, (nidx, s)))
            rec(i + 1, chosen)
            chosen.pop()
            usage[nidx, sl] -= task.gpus
            mem[nidx, sl] -= task.memory_gb
        # 拒绝
        rec(i + 1, chosen)

    rec(0, [])

    schedule = []
    for i, (nidx, s) in best["schedule"]:
        task = inst.tasks[i]
        schedule.append({
            "task": task.id,
            "node": inst.nodes[nidx].id,
            "start": int(s),
            "duration": task.duration,
            "gpus": task.gpus,
            "priority": task.priority,
            "tier": task.tier,
        })
    schedule.sort(key=lambda r: (r["start"], r["node"], r["task"]))
    return {
        "count": best["count"],
        "weighted": best["weighted"],
        "schedule": schedule,
        "nodes_visited": visited,
        "runtime_s": time.perf_counter() - start,
    }
