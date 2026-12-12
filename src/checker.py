"""独立可行性校验器。

与任何求解器解耦：输入算例与调度表（仅需 task / node / start 三个字段），
逐项检查任务唯一性、释放/截止时间、节点可用窗口、GPU/显存容量与连续占用。
所有报告中的调度都必须先通过本校验器。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from collections import defaultdict

import numpy as np

from .instance import Instance


@dataclass
class CheckIssue:
    category: str
    detail: str
    task: str | None = None
    node: str | None = None
    time: int | None = None


@dataclass
class CheckResult:
    ok: bool
    issues: list[CheckIssue] = field(default_factory=list)
    checks: list[dict] = field(default_factory=list)

    def summary_text(self) -> str:
        lines = []
        for c in self.checks:
            mark = "PASS" if c["passed"] else "FAIL"
            lines.append(f"[{mark}] {c['name']}: {c['detail']}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "checks": self.checks,
            "issues": [issue.__dict__ for issue in self.issues],
        }


def check_schedule(inst: Instance, schedule: list[dict]) -> CheckResult:
    """逐项校验调度表。

    schedule 中每个元素至少包含：task（任务 id）、node（节点 id）、start（整数）。
    结束时段由 start + p_i - 1 推导，不接受外部给定的 end 覆盖任务时长。
    """
    issues: list[CheckIssue] = []
    checks: list[dict] = []

    def add_check(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    tasks = {t.id: t for t in inst.tasks}
    nodes = {n.id: n for n in inst.nodes}

    # 1) 字段完整性
    missing = []
    for k, r in enumerate(schedule):
        for key in ("task", "node", "start"):
            if key not in r:
                missing.append((k, key))
    add_check("字段完整性", not missing,
              "所有记录包含 task/node/start" if not missing
              else f"缺失字段: {missing[:5]}")
    for k, key in missing[:20]:
        issues.append(CheckIssue("字段完整性", f"第 {k} 条记录缺少 {key}"))

    # 2) 任务/节点合法性
    bad_task = [r for r in schedule if r.get("task") not in tasks]
    bad_node = [r for r in schedule if r.get("node") not in nodes]
    add_check("任务编号合法", not bad_task,
              "全部任务编号存在" if not bad_task else f"{len(bad_task)} 条记录任务编号非法")
    add_check("节点编号合法", not bad_node,
              "全部节点编号存在" if not bad_node else f"{len(bad_node)} 条记录节点编号非法")
    for r in bad_task[:10]:
        issues.append(CheckIssue("任务编号合法", "未知任务", task=str(r.get("task"))))
    for r in bad_node[:10]:
        issues.append(CheckIssue("节点编号合法", "未知节点", node=str(r.get("node"))))

    valid = [r for r in schedule if r.get("task") in tasks and r.get("node") in nodes]

    # 3) 任务至多一次
    counts = defaultdict(int)
    for r in valid:
        counts[r["task"]] += 1
    dup = {tid: c for tid, c in counts.items() if c > 1}
    add_check("任务至多一次", not dup,
              "无重复任务" if not dup else f"重复任务: {list(dup.items())[:5]}")
    for tid, c in list(dup.items())[:10]:
        issues.append(CheckIssue("任务至多一次", f"任务被安排 {c} 次", task=tid))

    # 4) 起始时段为整数
    bad_int = [r for r in valid if not isinstance(r["start"], (int, np.integer))]
    add_check("起始时段为整数", not bad_int,
              "全部为整数" if not bad_int else f"{len(bad_int)} 条记录非整数")
    for r in bad_int[:10]:
        issues.append(CheckIssue("起始时段为整数", f"start={r['start']}", task=r["task"]))

    valid_int = [r for r in valid if isinstance(r["start"], (int, np.integer))]
    valid_int = [r for r in valid_int if 0 <= int(r["start"]) < inst.horizon]
    bad_horizon = [r for r in valid if r not in valid_int]
    add_check("起始时段在时域内", not bad_horizon,
              "全部在 [0,T-1]" if not bad_horizon else f"{len(bad_horizon)} 条越界")

    # 5) 释放时刻与截止时间
    bad_release = []
    bad_deadline = []
    for r in valid_int:
        t = tasks[r["task"]]
        s = int(r["start"])
        e = s + t.duration - 1
        if s < t.release:
            bad_release.append((r["task"], s, t.release))
        if e > t.deadline:
            bad_deadline.append((r["task"], e, t.deadline))
    add_check("释放时刻约束", not bad_release,
              "全部不早于释放时刻" if not bad_release else f"{len(bad_release)} 条违约")
    add_check("截止时间约束", not bad_deadline,
              "全部不晚于截止时间" if not bad_deadline else f"{len(bad_deadline)} 条违约")
    for tid, s, r in bad_release[:10]:
        issues.append(CheckIssue("释放时刻约束", f"start={s} < release={r}", task=tid, time=s))
    for tid, e, d in bad_deadline[:10]:
        issues.append(CheckIssue("截止时间约束", f"end={e} > deadline={d}", task=tid, time=e))

    # 6) 节点可用窗口与单任务容量
    bad_window = []
    bad_fit = []
    bad_mem_fit = []
    for r in valid_int:
        t = tasks[r["task"]]
        nd = nodes[r["node"]]
        s = int(r["start"])
        e = s + t.duration - 1
        if s < nd.avail_start or e > nd.avail_end:
            bad_window.append((r["task"], r["node"], s, e))
        if t.gpus > nd.gpus:
            bad_fit.append((r["task"], r["node"], t.gpus, nd.gpus))
        if t.memory_gb > nd.memory_gb:
            bad_mem_fit.append((r["task"], r["node"], t.memory_gb, nd.memory_gb))
    add_check("节点可用窗口", not bad_window,
              "全部落在节点可用窗口内" if not bad_window else f"{len(bad_window)} 条违约")
    add_check("单任务 GPU 容量", not bad_fit,
              "全部任务 GPU 需求不超过节点容量" if not bad_fit else f"{len(bad_fit)} 条违约")
    add_check("单任务显存容量", not bad_mem_fit,
              "全部任务显存需求不超过节点容量" if not bad_mem_fit else f"{len(bad_mem_fit)} 条违约")
    for row in bad_window[:10]:
        issues.append(CheckIssue("节点可用窗口", str(row), task=row[0], node=row[1]))
    for row in bad_fit[:10]:
        issues.append(CheckIssue("单任务 GPU 容量", str(row), task=row[0], node=row[1]))
    for row in bad_mem_fit[:10]:
        issues.append(CheckIssue("单任务显存容量", str(row), task=row[0], node=row[1]))

    # 7) 每节点每时段 GPU / 显存容量
    usage = defaultdict(int)
    mem_use = defaultdict(int)
    for r in valid_int:
        t = tasks[r["task"]]
        s = int(r["start"])
        for tt in range(s, s + t.duration):
            usage[(r["node"], tt)] += t.gpus
            mem_use[(r["node"], tt)] += t.memory_gb

    gpu_over = []
    mem_over = []
    for (nid, tt), used in usage.items():
        nd = nodes[nid]
        if used > nd.gpus:
            gpu_over.append((nid, tt, used, nd.gpus))
    for (nid, tt), used in mem_use.items():
        nd = nodes[nid]
        if used > nd.memory_gb:
            mem_over.append((nid, tt, used, nd.memory_gb))
    add_check("节点 GPU 容量", not gpu_over,
              "所有节点-时段 GPU 占用不超容量" if not gpu_over
              else f"{len(gpu_over)} 个节点-时段超容")
    add_check("节点显存容量", not mem_over,
              "所有节点-时段显存占用不超容量" if not mem_over
              else f"{len(mem_over)} 个节点-时段超容")
    for row in gpu_over[:10]:
        issues.append(CheckIssue("节点 GPU 容量", f"used={row[2]} > cap={row[3]}",
                                 node=row[0], time=row[1]))
    for row in mem_over[:10]:
        issues.append(CheckIssue("节点显存容量", f"used={row[2]} > cap={row[3]}",
                                 node=row[0], time=row[1]))

    # 8) 连续占用（由 start 推导，记录时长与任务时长的一致性）
    noncontinuous = [r for r in valid_int
                     if r.get("duration") is not None
                     and int(r["duration"]) != tasks[r["task"]].duration]
    add_check("连续占用", not noncontinuous,
              "任务在 [start, start+p-1] 连续占用；记录时长与算例一致"
              if not noncontinuous else f"{len(noncontinuous)} 条记录时长不一致")

    return CheckResult(ok=not issues, issues=issues, checks=checks)


def assert_feasible(inst: Instance, schedule: list[dict], name: str = "schedule") -> CheckResult:
    res = check_schedule(inst, schedule)
    if not res.ok:
        raise AssertionError(f"{name} 未通过可行性校验:\n{res.summary_text()}\n"
                             f"前 10 条问题: {res.issues[:10]}")
    return res
