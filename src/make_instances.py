"""生成并保存四个算例。

- instance_small.json：单位时长/单位 GPU，8 任务，用于 MCMF 特例 A 与穷举验证；
- instance_tiny.json ：2 节点、5 个多 GPU 任务，用于 MILP 穷举验证；
- instance_main.json ：主算例，完成率约 75%–90%；
- instance_large.json：120 任务，用于 MCMF/贪心规模实验。

所有算例固定 seed，可完全复现。
"""
from __future__ import annotations

from pathlib import Path

from .instance import (
    Instance, Node, generate_instance, generate_tiny_instance,
    generate_unit_instance, summarize,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# 主算例参数（由参数扫描选定，见报告“算例设计”一节）
MAIN_NODES = [
    Node("N1-A100x8", 8, 640, 0, 39, 1.6, 0.34, 0.86),
    Node("N2-A100x8", 8, 640, 0, 31, 1.6, 0.34, 1.02),
    Node("N3-H800x4", 4, 320, 8, 39, 2.2, 0.68, 0.74),
    Node("N4-A100x4", 4, 320, 0, 19, 1.1, 0.34, 0.94),
]
MAIN_CONFIG = dict(n_tasks=56, tightness=0.30, seed=2027, batch_sigma=1.2,
                   nodes=MAIN_NODES, gpu_probs=(0.25, 0.25, 0.35, 0.15))
LARGE_CONFIG = dict(n_tasks=120, tightness=0.55, seed=2027, batch_sigma=2.0)


def build_all(force: bool = False) -> dict[str, Instance]:
    DATA.mkdir(parents=True, exist_ok=True)
    out: dict[str, Instance] = {}

    p = DATA / "instance_small.json"
    if force or not p.exists():
        generate_unit_instance().save(p)
    out["small"] = Instance.load(p)

    p = DATA / "instance_tiny.json"
    if force or not p.exists():
        generate_tiny_instance().save(p)
    out["tiny"] = Instance.load(p)

    p = DATA / "instance_main.json"
    if force or not p.exists():
        generate_instance(name="main", **MAIN_CONFIG).save(p)
    out["main"] = Instance.load(p)

    p = DATA / "instance_large.json"
    if force or not p.exists():
        generate_instance(name="large", **LARGE_CONFIG).save(p)
    out["large"] = Instance.load(p)
    return out


def ensure_all() -> dict[str, Instance]:
    return build_all(force=False)


def main() -> None:
    insts = build_all(force=True)
    for name, inst in insts.items():
        print(f"[{name}]")
        print(summarize(inst))


if __name__ == "__main__":
    main()
