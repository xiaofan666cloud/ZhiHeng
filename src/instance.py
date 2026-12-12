"""算例数据模型与生成器。

时间离散化约定（代码内部使用 0-based）：
- 调度时域为 T 个时段，编号 0..T-1；
- 任务 i 若在 s 时段启动、持续 p_i 个时段，则占用 s..s+p_i-1；
- release r_i 表示最早可启动时段，deadline d_i 表示最晚完成时段（含）；
- 节点可用窗口 [avail_start, avail_end] 为闭区间。

所有文件读写均使用 pathlib.Path 并显式指定 utf-8，保证中文路径下的可复现性。
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace
from pathlib import Path
import json

import numpy as np


@dataclass(frozen=True)
class Node:
    id: str
    gpus: int
    memory_gb: int
    avail_start: int
    avail_end: int
    p_idle_kw: float
    p_gpu_kw: float
    price_base: float

    def available(self, t: int) -> bool:
        return self.avail_start <= t <= self.avail_end

    @property
    def windows(self) -> int:
        return self.avail_end - self.avail_start + 1


@dataclass(frozen=True)
class Task:
    id: str
    release: int
    deadline: int
    duration: int
    gpus: int
    memory_gb: int
    priority: int
    tier: int

    @property
    def weight(self) -> int:
        return self.priority

    @property
    def min_end(self) -> int:
        """无等待完成的最早完成时段。"""
        return self.release + self.duration - 1

    @property
    def slack(self) -> int:
        return self.deadline - self.min_end


def _feasible_starts(task: Task, node: Node) -> range:
    if task.gpus > node.gpus or task.memory_gb > node.memory_gb:
        return range(0)
    lo = max(task.release, node.avail_start)
    hi = min(task.deadline - task.duration + 1, node.avail_end - task.duration + 1)
    if hi < lo:
        return range(0)
    return range(lo, hi + 1)


@dataclass
class Instance:
    name: str
    horizon: int
    nodes: list[Node]
    tasks: list[Task]
    tou: list[float]          # 分时电价系数，长度 T
    seed: int = 0

    # ---------- 基本查询 ----------
    def price(self, node: Node, t: int) -> float:
        """元/kWh。"""
        return node.price_base * self.tou[t]

    def feasible_starts(self, task: Task, node: Node) -> range:
        return _feasible_starts(task, node)

    def feasible_options(self, task: Task) -> list[tuple[int, int]]:
        opts: list[tuple[int, int]] = []
        for n, node in enumerate(self.nodes):
            for s in self.feasible_starts(task, node):
                opts.append((n, s))
        return opts

    def task_by_id(self, tid: str) -> Task:
        for t in self.tasks:
            if t.id == tid:
                return t
        raise KeyError(tid)

    def node_by_id(self, nid: str) -> Node:
        for n in self.nodes:
            if n.id == nid:
                return n
        raise KeyError(nid)

    def node_index(self, nid: str) -> int:
        for k, n in enumerate(self.nodes):
            if n.id == nid:
                return k
        raise KeyError(nid)

    def gpu_capacity(self, t: int) -> int:
        """时段 t 各节点可用 GPU 总数（聚合容量）。"""
        return sum(n.gpus for n in self.nodes if n.available(t))

    # ---------- 能耗 ----------
    def energy_kwh(self, task: Task, node: Node, start: int) -> float:
        """任务占用期间的动态能耗（不含节点空闲功耗）。"""
        return task.gpus * task.duration * node.p_gpu_kw

    def energy_cost(self, task: Task, node: Node, start: int) -> float:
        return sum(
            task.gpus * node.p_gpu_kw * self.price(node, t)
            for t in range(start, start + task.duration)
        )

    # ---------- 序列化 ----------
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "horizon": self.horizon,
            "seed": self.seed,
            "tou": self.tou,
            "nodes": [asdict(n) for n in self.nodes],
            "tasks": [asdict(t) for t in self.tasks],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Instance":
        return cls(
            name=d["name"],
            horizon=d["horizon"],
            nodes=[Node(**x) for x in d["nodes"]],
            tasks=[Task(**x) for x in d["tasks"]],
            tou=d["tou"],
            seed=d.get("seed", 0),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> "Instance":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # ---------- 灵敏度辅助 ----------
    def with_slack_scale(self, factor: float) -> "Instance":
        """按比例缩放每个任务的截止松弛量（保持任务集合与释放时刻不变）。

        factor < 1 表示收紧截止时间，factor > 1 表示放松。
        截止时间不会早于无等待完成时刻，也不会超过调度时域末端。
        """
        tasks = []
        for t in self.tasks:
            new_slack = max(0, int(round(t.slack * factor)))
            deadline = min(self.horizon - 1, t.min_end + new_slack)
            tasks.append(replace(t, deadline=deadline))
        return Instance(self.name, self.horizon, self.nodes, tasks, self.tou, self.seed)


def _tou_profile(T: int, seed: int = 0) -> list[float]:
    """构造分时电价系数：夜间低谷、傍晚高峰、其余平段。"""
    arr = np.ones(T, dtype=float)
    for t in range(T):
        h = t % 24
        if 0 <= h < 7:
            arr[t] = 0.68
        elif 10 <= h < 15:
            arr[t] = 0.92
        elif 18 <= h < 22:
            arr[t] = 1.28
        else:
            arr[t] = 1.0
    # 轻微、可复现的日内扰动，避免所有节点价格完全同步
    rng = np.random.default_rng(seed + 991)
    arr *= rng.normal(1.0, 0.018, size=T)
    return [round(float(x), 4) for x in arr]


def default_nodes() -> list[Node]:
    return [
        Node("N1-A100x8", 8, 640, 0, 47, 1.6, 0.34, 0.86),
        Node("N2-A100x8", 8, 640, 0, 35, 1.6, 0.34, 1.02),
        Node("N3-H800x4", 4, 320, 8, 47, 2.2, 0.68, 0.74),
        Node("N4-A100x4", 4, 320, 0, 23, 1.1, 0.34, 0.94),
    ]


def generate_instance(
    name: str = "main",
    n_tasks: int = 58,
    horizon: int = 48,
    seed: int = 2026,
    tightness: float = 0.75,
    batch_sigma: float = 2.6,
    nodes: list[Node] | None = None,
    gpu_probs: tuple[float, float, float, float] = (0.36, 0.29, 0.25, 0.10),
    mem_probs: tuple[float, float, float] = (0.25, 0.45, 0.30),
) -> Instance:
    """生成一个带有优先级、释放时刻与截止时间的算例。

    - 任务规模按 GPU 卡数分为 1/2/4/8 四档；显存按每卡 20/40/80GB 抽取；
    - 释放时刻在多个到达批次附近聚集，制造局部拥塞；
    - 截止时间 = release + duration - 1 + slack * tightness；
    - tightness < 1 表示截止更紧，用于把主算例从“全部完成”调到 75%–90%。

    生成器保证每个任务至少在一个节点上存在可行起始时段。
    """
    rng = np.random.default_rng(seed)
    if nodes is None:
        nodes = default_nodes()

    batch_centers = [2, 14, 26, 34]
    batch_weights = [0.30, 0.27, 0.25, 0.18]

    tasks: list[Task] = []
    attempts = 0
    max_gpus = max(n.gpus for n in nodes)
    max_mem = max(n.memory_gb for n in nodes)

    while len(tasks) < n_tasks and attempts < n_tasks * 500:
        attempts += 1
        duration = int(rng.choice([2, 3, 4, 5, 6, 8],
                                  p=[0.10, 0.20, 0.26, 0.18, 0.16, 0.10]))
        gpus = int(rng.choice([1, 2, 4, 8], p=gpu_probs))
        if gpus > max_gpus:
            continue
        mem_per_gpu = int(rng.choice([20, 40, 80], p=mem_probs))
        memory = gpus * mem_per_gpu
        if memory > max_mem:
            continue

        batch = int(rng.choice(len(batch_centers), p=batch_weights))
        center = batch_centers[batch]
        release = int(np.clip(rng.normal(center, batch_sigma),
                              0, horizon - duration))
        if release > horizon - duration:
            continue

        tier = int(rng.choice([1, 2, 3], p=[0.46, 0.34, 0.20]))
        priority = {1: 1, 2: 3, 3: 5}[tier]

        if tier == 3:
            base_slack = rng.choice([2, 4, 6, 8, 12], p=[0.18, 0.26, 0.24, 0.20, 0.12])
        elif tier == 2:
            base_slack = rng.choice([4, 6, 8, 12, 16], p=[0.18, 0.24, 0.24, 0.22, 0.12])
        else:
            base_slack = rng.choice([6, 8, 12, 16, 20, 24],
                                    p=[0.12, 0.18, 0.24, 0.22, 0.16, 0.08])
        slack = max(0, int(round(float(base_slack) * tightness)))
        deadline = min(horizon - 1, release + duration - 1 + slack)

        t = Task(
            id=f"T{len(tasks) + 1:03d}",
            release=release,
            deadline=deadline,
            duration=duration,
            gpus=gpus,
            memory_gb=memory,
            priority=priority,
            tier=tier,
        )
        if not any(len(_feasible_starts(t, n)) > 0 for n in nodes):
            continue
        tasks.append(t)

    if len(tasks) < n_tasks:
        raise RuntimeError(f"only generated {len(tasks)} / {n_tasks} tasks")

    return Instance(name=name, horizon=horizon, nodes=nodes, tasks=tasks,
                    tou=_tou_profile(horizon, seed), seed=seed)


def generate_unit_instance(
    name: str = "small",
    n_tasks: int = 8,
    horizon: int = 3,
    seed: int = 19,
) -> Instance:
    """构造“单位时长 + 单位 GPU”小算例，用于 MCMF 精确特例与穷举验证。

    两个节点容量分别为 2 与 1，时域很短，因此并非所有任务都能完成，
    可以同时验证最大完成数与加权完成数。
    """
    nodes = [
        Node("M1", 2, 80, 0, horizon - 1, 1.0, 0.35, 0.90),
        Node("M2", 1, 80, 0, horizon - 1, 1.1, 0.40, 0.84),
    ]
    rng = np.random.default_rng(seed)
    tasks: list[Task] = []
    for i in range(n_tasks):
        release = int(rng.integers(0, horizon))
        deadline = int(rng.integers(release, horizon))
        tier = int(rng.choice([1, 2, 3], p=[0.4, 0.35, 0.25]))
        tasks.append(Task(f"S{i + 1:02d}", release, deadline, 1, 1, 20,
                          {1: 1, 2: 3, 3: 5}[tier], tier))
    return Instance(name, horizon, nodes, tasks, _tou_profile(horizon, seed), seed)


def generate_tiny_instance(name: str = "tiny", seed: int = 11) -> Instance:
    """2 节点、5 个多 GPU 任务的小算例，用于 MILP 穷举验证。"""
    nodes = [
        Node("A", 4, 320, 0, 7, 1.2, 0.34, 0.86),
        Node("B", 2, 160, 0, 7, 1.0, 0.60, 0.76),
    ]
    tasks = [
        Task("X1", 0, 4, 2, 2, 80, 5, 3),
        Task("X2", 1, 6, 3, 4, 160, 3, 2),
        Task("X3", 0, 5, 2, 1, 40, 1, 1),
        Task("X4", 2, 7, 2, 2, 80, 3, 2),
        Task("X5", 3, 7, 3, 1, 20, 5, 3),
    ]
    return Instance(name, 8, nodes, tasks, _tou_profile(8, seed), seed)


def load_or_generate(path: str | Path, **kwargs) -> Instance:
    p = Path(path)
    if p.exists():
        return Instance.load(p)
    inst = generate_instance(**kwargs)
    inst.save(p)
    return inst


def summarize(inst: Instance) -> dict:
    total_cap = sum(
        n.gpus * (n.avail_end - n.avail_start + 1) for n in inst.nodes
    )
    demand = sum(t.gpus * t.duration for t in inst.tasks)
    return {
        "name": inst.name,
        "horizon": inst.horizon,
        "n_nodes": len(inst.nodes),
        "n_tasks": len(inst.tasks),
        "total_gpu_hours": total_cap,
        "task_gpu_hours": demand,
        "workload_ratio": round(demand / total_cap, 4),
        "priority_counts": {
            str(k): sum(1 for t in inst.tasks if t.priority == k)
            for k in sorted({t.priority for t in inst.tasks})
        },
        "gpu_counts": {
            str(k): sum(1 for t in inst.tasks if t.gpus == k)
            for k in sorted({t.gpus for t in inst.tasks})
        },
        "duration_counts": {
            str(k): sum(1 for t in inst.tasks if t.duration == k)
            for k in sorted({t.duration for t in inst.tasks})
        },
    }


if __name__ == "__main__":
    inst = generate_instance()
    inst.save("data/instance_main.json")
    print(json.dumps(summarize(inst), ensure_ascii=False, indent=2))
