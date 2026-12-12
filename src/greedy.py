"""贪心/基线调度算法。

提供了多种排序规则与候选选择规则，并支持多起点随机贪心。所有结果都通过
独立 checker 校验，并与 MILP/MCMF 使用同一套指标口径。
"""
from __future__ import annotations

import time
import numpy as np

from .instance import Instance, Task
from .checker import assert_feasible
from .metrics import compute_metrics


def _weight(weights: dict[str, float] | None, task: Task) -> float:
    if weights is None:
        return float(task.priority)
    return float(weights.get(task.id, task.priority))


def _order_key(task: Task, weights, order: str, rng: np.random.Generator | None):
    w = _weight(weights, task)
    if order == "priority":
        return (-w, task.deadline, -task.duration, task.id)
    if order == "edf":
        return (task.deadline, -w, -task.duration, task.id)
    if order == "slack":
        return (task.slack, -w, task.deadline, task.id)
    if order == "gpu":
        return (-task.gpus, -w, task.deadline, task.id)
    if order == "random":
        return (rng.random(),)
    if order == "energy":
        return (-w, task.duration * task.gpus, task.deadline, task.id)
    raise ValueError(f"unknown order: {order}")


def greedy_schedule(
    inst: Instance,
    weights: dict[str, float] | None = None,
    order: str = "priority",
    option: str = "earliest",
    seed: int = 0,
    dt_hours: float = 1.0,
) -> dict:
    """单次贪心：按 order 排序任务，逐任务选择 option 规则下最优的可行放置。"""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    T = inst.horizon
    M = len(inst.nodes)
    usage = np.zeros((M, T), dtype=int)
    mem = np.zeros((M, T), dtype=int)
    schedule: list[dict] = []

    tasks = sorted(inst.tasks, key=lambda t: _order_key(t, weights, order, rng))
    for task in tasks:
        best = None
        best_score = None
        for n, node in enumerate(inst.nodes):
            for s in inst.feasible_starts(task, node):
                sl = slice(s, s + task.duration)
                if (usage[n, sl] + task.gpus > node.gpus).any():
                    continue
                if (mem[n, sl] + task.memory_gb > node.memory_gb).any():
                    continue
                e_cost = inst.energy_cost(task, node, s)
                inc_peak = max(float((usage[n, s + k] + task.gpus) / node.gpus)
                               for k in range(task.duration))
                if option == "earliest":
                    score = (s, inc_peak, e_cost, n)
                elif option == "balanced":
                    score = (inc_peak, s, e_cost, n)
                elif option == "energy":
                    score = (e_cost, s, inc_peak, n)
                elif option == "deadline":
                    score = (s + task.duration, inc_peak, e_cost, n)
                else:
                    raise ValueError(f"unknown option: {option}")
                if best_score is None or score < best_score:
                    best_score = score
                    best = (n, s)
        if best is None:
            continue
        n, s = best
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
    assert_feasible(inst, schedule, f"greedy-{order}-{option}")
    metrics = compute_metrics(inst, schedule, weights=weights, dt_hours=dt_hours)
    return {
        "algo": f"greedy-{order}-{option}",
        "order": order,
        "option": option,
        "schedule": schedule,
        "metrics": metrics,
        "runtime_s": time.perf_counter() - t0,
        "status": "FEASIBLE",
    }


def greedy_multistart(
    inst: Instance,
    weights: dict[str, float] | None = None,
    n_starts: int = 24,
    seed: int = 0,
    dt_hours: float = 1.0,
) -> dict:
    """多起点贪心：枚举若干排序/选择规则并做随机排序，取综合最优。"""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    rules = [
        ("priority", "earliest"), ("priority", "balanced"), ("priority", "energy"),
        ("edf", "earliest"), ("edf", "balanced"),
        ("slack", "earliest"), ("slack", "balanced"),
        ("gpu", "earliest"), ("gpu", "balanced"),
    ]
    best = None
    best_key = None
    for order, option in rules:
        res = greedy_schedule(inst, weights, order, option, seed=seed, dt_hours=dt_hours)
        key = (res["metrics"]["count"], res["metrics"]["weighted"],
               -res["metrics"]["energy_cost"], -res["metrics"]["peak_util"])
        if best_key is None or key > best_key:
            best_key = key
            best = res

    for k in range(max(0, n_starts - len(rules))):
        order = "random" if k % 2 == 0 else "priority"
        option = ["earliest", "balanced", "energy"][k % 3]
        res = greedy_schedule(inst, weights, order, option,
                              seed=seed + 1 + k, dt_hours=dt_hours)
        key = (res["metrics"]["count"], res["metrics"]["weighted"],
               -res["metrics"]["energy_cost"], -res["metrics"]["peak_util"])
        if key > best_key:
            best_key = key
            best = res

    best = dict(best)
    best["algo"] = "greedy-multistart"
    best["runtime_s"] = time.perf_counter() - t0
    return best
