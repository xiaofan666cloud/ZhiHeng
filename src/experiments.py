"""实验运行入口。

用法：
    python -m src.experiments                # 复现全部实验
    python -m src.experiments --stage main   # 只跑主算例
    python -m src.experiments --stage priority
    python -m src.experiments --stage tightness
    python -m src.experiments --stage energy
    python -m src.experiments --stage peak
    python -m src.experiments --stage algorithms
    python -m src.experiments --stage verification

所有调度均先通过 src.checker 的独立校验，再计算统一指标。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .checker import check_schedule
from .exhaustive import brute_force_tiny, brute_force_unit
from .greedy import greedy_multistart, greedy_schedule
from .instance import Instance, summarize
from .make_instances import DATA, ensure_all
from .mcmf import (
    demo_duplicate_task, demo_multi_gpu, solve_interval_fixed,
    solve_relaxation_and_repair, solve_unit_assignment,
)
from .milp import solve_milp
from .metrics import compute_metrics

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SCHED = RESULTS / "schedules"
LOGS = RESULTS / "logs"
RUNS = RESULTS / "runs.jsonl"
SUMMARY = RESULTS / "summary.json"

MAIN_LIMIT = 120.0
SENS_LIMIT = 90.0
LARGE_LIMIT = 120.0
MIP_GAP = 1e-6


def ensure_dirs() -> None:
    for p in (RESULTS, SCHED, LOGS, ROOT / "figures", ROOT / "report"):
        p.mkdir(parents=True, exist_ok=True)


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def _read_runs() -> list[dict]:
    if not RUNS.exists():
        return []
    seen: dict[str, dict] = {}
    for line in RUNS.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        rid = row.get("run_id")
        if rid:
            seen[rid] = row
    return list(seen.values())


def refresh_csv() -> None:
    """从 runs.jsonl 重建所有 CSV，保证数值与明细一致。"""
    rows = _read_runs()
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "all_runs.csv", index=False, encoding="utf-8-sig")
    mapping = {
        "main": "main_result.csv",
        "priority": "priority_strategies.csv",
        "tightness": "tightness_sensitivity.csv",
        "energy": "energy_sensitivity.csv",
        "peak": "peak_sensitivity.csv",
    }
    for exp, fname in mapping.items():
        sub = df[df["experiment"] == exp]
        if len(sub):
            sub.to_csv(RESULTS / fname, index=False, encoding="utf-8-sig")
    sub = df[df["experiment"].isin(["main", "algorithms"])]
    if len(sub):
        sub.to_csv(RESULTS / "algorithm_comparison.csv", index=False,
                   encoding="utf-8-sig")


class RunLogger:
    """每个 run 一行 JSONL，立即 flush；支持 resume 与独立日志文件。"""

    def __init__(self) -> None:
        ensure_dirs()
        self.path = LOGS / f"experiments_{time.strftime('%Y%m%d_%H%M%S')}.log"
        self.completed = set()
        for row in _read_runs():
            if row.get("run_id") and row.get("status") not in ("ERROR", "INVALID"):
                self.completed.add(row["run_id"])
        self.log(f"日志文件: {self.path}")
        self.log(f"已完成 run 数: {len(self.completed)}")

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()

    def record(self, row: dict) -> None:
        row["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(RUNS, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=float) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.completed.add(row["run_id"])
        refresh_csv()
        self.log(f"run_id={row['run_id']} status={row['status']} "
                 f"count={row['count']} weighted={row['weighted']:.0f} "
                 f"runtime={row['runtime_s']:.1f}s gap={row['mip_gap']:.4g}")

    def skip(self, run_id: str) -> bool:
        return run_id in self.completed


def _make_row(res, run_id: str, experiment: str, inst: Instance,
              scheme: str | None, algorithm: str, mode: str | None,
              **extra) -> dict:
    """把 MILP dataclass、MCMF FlowResult 或算法 dict 统一成一行结果。"""
    if isinstance(res, dict):
        metrics = res.get("metrics") or {}
        status = res.get("status", "FEASIBLE")
        runtime = res.get("runtime_s", 0.0)
        gap = res.get("mip_gap", 0.0)
        objective = res.get("objective", np.nan)
        n_vars = res.get("n_vars", 0)
        n_cons = res.get("n_cons", 0)
        upper_count = res.get("upper_count", np.nan)
        upper_weighted = res.get("upper_weighted", np.nan)
        note = res.get("note", "")
        schedule = res.get("schedule", [])
    else:
        metrics = getattr(res, "metrics", {}) or {}
        status = getattr(res, "status", "")
        runtime = getattr(res, "runtime_s", 0.0)
        gap = getattr(res, "mip_gap", 0.0)
        objective = getattr(res, "objective", np.nan)
        n_vars = getattr(res, "n_vars", 0)
        n_cons = getattr(res, "n_cons", 0)
        upper_count = getattr(res, "upper_count", np.nan)
        upper_weighted = getattr(res, "upper_weighted", np.nan)
        note = getattr(res, "note", "")
        schedule = getattr(res, "schedule", [])

    chk = check_schedule(inst, schedule) if schedule else None
    if chk is not None and not chk.ok:
        status = "INVALID"
        note = (note + " | " if note else "") + "checker 未通过: " + chk.summary_text()[:300]

    if not metrics and schedule and (chk is None or chk.ok):
        metrics = compute_metrics(inst, schedule)
    row = {
        "run_id": run_id,
        "experiment": experiment,
        "instance": inst.name,
        "scheme": scheme or "",
        "algorithm": algorithm,
        "mode": mode or "",
        "status": status,
        "count": int(metrics.get("count", 0)),
        "completion_rate": float(metrics.get("completion_rate", 0.0)),
        "weighted": float(metrics.get("weighted", 0.0)),
        "high_priority_rate": float(metrics.get("high_priority_rate", 0.0)),
        "energy_kwh": float(metrics.get("energy_kwh", 0.0)),
        "energy_cost": float(metrics.get("energy_cost", 0.0)),
        "peak_util": float(metrics.get("peak_util", 0.0)),
        "load_cv": float(metrics.get("load_cv", 0.0)),
        "avg_wait": float(metrics.get("avg_wait", 0.0)),
        "max_wait": float(metrics.get("max_wait", 0.0)),
        "runtime_s": float(runtime),
        "mip_gap": float(gap),
        "objective": float(objective) if objective is not None else np.nan,
        "n_vars": int(n_vars),
        "n_cons": int(n_cons),
        "upper_count": float(upper_count) if upper_count is not None else np.nan,
        "upper_weighted": float(upper_weighted) if upper_weighted is not None else np.nan,
        "seed": int(inst.seed),
        "checker_ok": bool(chk.ok) if chk is not None else False,
        "note": note,
    }
    row.update(extra)
    return row


def save_schedule(run_id: str, schedule: list[dict]) -> str | None:
    if not schedule:
        return None
    df = pd.DataFrame(schedule)
    df["end"] = df["start"] + df["duration"] - 1
    df = df.sort_values(["start", "node", "task"])
    path = SCHED / f"{_safe_name(run_id)}.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path.name


def weight_schemes(inst: Instance) -> dict[str, dict[str, float]]:
    """3 种核心权重方案：均匀、三档优先级、截止压力。"""
    uniform = {t.id: 1.0 for t in inst.tasks}
    tier = {t.id: float(t.priority) for t in inst.tasks}
    pressure = {t.id: 1.0 + 3.0 / (t.slack + 1.0) for t in inst.tasks}
    return {"uniform": uniform, "tier": tier, "pressure": pressure}


def _low_price_share(inst: Instance, schedule: list[dict]) -> float:
    total = 0.0
    low = 0.0
    for r in schedule:
        t = inst.task_by_id(r["task"])
        node = inst.node_by_id(r["node"])
        s = int(r["start"])
        for tt in range(s, s + t.duration):
            e = t.gpus * node.p_gpu_kw
            total += e
            if inst.tou[tt] < 0.85:
                low += e
    return low / total if total > 0 else 0.0


def _error_row(run_id: str, experiment: str, inst: Instance, scheme: str | None,
               algorithm: str, mode: str | None, exc: Exception) -> dict:
    return {
        "run_id": run_id, "experiment": experiment, "instance": inst.name,
        "scheme": scheme or "", "algorithm": algorithm, "mode": mode or "",
        "status": "ERROR", "count": 0, "completion_rate": 0.0, "weighted": 0.0,
        "high_priority_rate": 0.0, "energy_kwh": 0.0, "energy_cost": 0.0,
        "peak_util": 0.0, "load_cv": 0.0, "avg_wait": 0.0, "max_wait": 0.0,
        "runtime_s": 0.0, "mip_gap": 0.0, "objective": np.nan, "n_vars": 0,
        "n_cons": 0, "upper_count": np.nan, "upper_weighted": np.nan,
        "seed": int(inst.seed), "checker_ok": False,
        "note": (str(exc) + " | " + traceback.format_exc())[:800],
    }


def _run_milp(logger: RunLogger, inst: Instance, run_id: str, experiment: str,
              scheme: str | None, mode: str, time_limit: float,
              extra_row: dict | None = None, **solver_kwargs):
    """执行一次 MILP，带超时、异常保护、即时落盘与 resume。"""
    if logger.skip(run_id):
        logger.log(f"skip {run_id}（已完成）")
        return None, None
    weights = weight_schemes(inst).get(scheme) if scheme else None
    logger.log(f"start {run_id} time_limit={time_limit:.0f}s mode={mode}")
    t0 = time.time()
    try:
        res = solve_milp(inst, weights=weights, mode=mode, time_limit=time_limit,
                         mip_rel_gap=MIP_GAP, **solver_kwargs)
    except Exception as exc:
        logger.record(_error_row(run_id, experiment, inst, scheme, "MILP", mode, exc))
        return None, None
    row = _make_row(res, run_id, experiment, inst, scheme, "MILP", mode,
                    time_limit_s=time_limit)
    if extra_row:
        row.update(extra_row)
    if experiment == "energy":
        row["low_price_share"] = _low_price_share(inst, res.schedule)
    if res.runtime_s > time_limit + 5:
        row["note"] = (row["note"] + " | " if row["note"] else "") + "运行时间超过 time_limit"
    save_schedule(run_id, res.schedule)
    logger.record(row)
    logger.log(f"done {run_id} elapsed={time.time() - t0:.1f}s status={res.status} "
               f"count={res.count}/{len(inst.tasks)}")
    return row, res


def _run_algorithm(logger: RunLogger, inst: Instance, run_id: str, experiment: str,
                   algorithm: str, fn, scheme: str | None = None,
                   mode: str | None = None, extra_row: dict | None = None):
    if logger.skip(run_id):
        logger.log(f"skip {run_id}（已完成）")
        return None
    logger.log(f"start {run_id}")
    t0 = time.time()
    try:
        res = fn()
    except Exception as exc:
        logger.record(_error_row(run_id, experiment, inst, scheme, algorithm, mode, exc))
        return None
    row = _make_row(res, run_id, experiment, inst, scheme, algorithm, mode)
    if extra_row:
        row.update(extra_row)
    if isinstance(res, dict):
        save_schedule(run_id, res.get("schedule", []))
    else:
        save_schedule(run_id, getattr(res, "schedule", []))
    logger.record(row)
    logger.log(f"done {run_id} elapsed={time.time() - t0:.1f}s status={row['status']} "
               f"count={row['count']}/{len(inst.tasks)}")
    return row


def run_main(insts: dict[str, Instance], logger: RunLogger, args) -> None:
    inst = insts["main"]
    rid = "main|main|MILP|completion|tier"
    row, res = _run_milp(logger, inst, rid, "main", "tier", "completion", MAIN_LIMIT)
    if row is not None and res is not None:
        m = compute_metrics(inst, res.schedule)
        with open(RESULTS / "main_analysis.json", "w", encoding="utf-8") as f:
            json.dump({"row": row, "checker": check_schedule(inst, res.schedule).to_dict(),
                       "metrics": {k: v for k, v in m.items()
                                   if k not in ("usage_matrix", "mem_matrix", "checker")}},
                      f, ensure_ascii=False, indent=2)


def run_priority(insts: dict[str, Instance], logger: RunLogger, args) -> None:
    inst = insts["main"]
    selected = args.schemes or ["uniform", "tier", "pressure"]
    for name in selected:
        rid = f"main|priority|MILP|completion|{name}"
        _run_milp(logger, inst, rid, "priority", name, "completion", SENS_LIMIT)
    # 优先级优先对照：同一三档权重，B=0、P=1e4
    rid = "main|priority|MILP|priority|tier"
    _run_milp(logger, inst, rid, "priority", "tier", "priority", SENS_LIMIT)


def run_tightness(insts: dict[str, Instance], logger: RunLogger, args) -> None:
    base = insts["main"]
    for f in (0.6, 0.8, 1.0, 1.2):
        inst = base.with_slack_scale(f)
        rid = f"main|tightness|MILP|completion|tier|slack{f:.1f}"
        _run_milp(logger, inst, rid, "tightness", "tier", "completion", SENS_LIMIT,
                  extra_row={"slack_scale": f})


def run_energy(insts: dict[str, Instance], logger: RunLogger, args) -> None:
    inst = insts["main"]
    for lam in (0.0, 1.0, 5.0, 20.0):
        rid = f"main|energy|MILP|completion|tier|lambdaE{lam:g}"
        _run_milp(logger, inst, rid, "energy", "tier", "completion", SENS_LIMIT,
                  extra_row={"lambda_energy": lam},
                  lambda_energy=lam, lambda_peak=0.0)


def run_peak(insts: dict[str, Instance], logger: RunLogger, args) -> None:
    inst = insts["main"]
    for lam in (0.0, 50.0, 200.0):
        rid = f"main|peak|MILP|completion|tier|lambdaQ{lam:g}"
        _run_milp(logger, inst, rid, "peak", "tier", "completion", SENS_LIMIT,
                  extra_row={"lambda_peak": lam},
                  lambda_energy=1.0, lambda_peak=lam)


def run_algorithms(insts: dict[str, Instance], logger: RunLogger, args) -> None:
    wanted = set(args.algos or ["milp", "greedy", "mcmf"])
    main_inst = insts["main"]
    large_inst = insts["large"]

    if "milp" in wanted:
        # 主算例 MILP 若已在 main 阶段完成，直接复用该行（experiment=main）
        _run_milp(logger, main_inst, "main|main|MILP|completion|tier", "main",
                  "tier", "completion", MAIN_LIMIT)
        _run_milp(logger, large_inst, "large|algorithms|MILP|completion|tier",
                  "algorithms", "tier", "completion", LARGE_LIMIT)

    if "greedy" in wanted:
        for name, order in (("greedy-multistart", None),
                            ("greedy-priority", "priority"),
                            ("greedy-edf", "edf")):
            def fn(inst=main_inst, order=order):
                if order is None:
                    return greedy_multistart(inst, n_starts=24, seed=0)
                return greedy_schedule(inst, order=order, option="earliest")
            rid = f"main|algorithms|{name}|none|tier"
            _run_algorithm(logger, main_inst, rid, "algorithms", name, fn)
        def lfn(inst=large_inst):
            return greedy_multistart(inst, n_starts=12, seed=0)
        _run_algorithm(logger, large_inst, "large|algorithms|greedy-multistart|none|tier",
                       "algorithms", "greedy-multistart", lfn)

    if "mcmf" in wanted:
        def mfn(inst=main_inst):
            return solve_relaxation_and_repair(inst)
        _run_algorithm(logger, main_inst, "main|algorithms|MCMF-relax+repair|none|tier",
                       "algorithms", "MCMF-relax+repair", mfn)
        def lmn(inst=large_inst):
            return solve_relaxation_and_repair(inst)
        _run_algorithm(logger, large_inst, "large|algorithms|MCMF-relax+repair|none|tier",
                       "algorithms", "MCMF-relax+repair", lmn)


def run_verification(insts: dict[str, Instance], logger: RunLogger, args) -> None:
    small = insts["small"]
    tiny = insts["tiny"]
    logger.log("verification: MCMF 精确特例 / 穷举 / 反例")

    bf = brute_force_unit(small)
    mcmf = solve_unit_assignment(small)
    milp_small = solve_milp(small, mode="completion", time_limit=30.0,
                            add_u_cuts=False, mip_rel_gap=1e-6)
    save_schedule("verify_unit_mcmf", mcmf.schedule)
    save_schedule("verify_unit_milp", milp_small.schedule)

    starts = {}
    sched_ids = {r["task"]: int(r["start"]) for r in bf["schedule"]}
    for t in small.tasks:
        if t.id in sched_ids:
            starts[t.id] = sched_ids[t.id]
        else:
            opts = small.feasible_options(t)
            starts[t.id] = int(opts[0][1]) if opts else 0
    fixed_inst = replace(
        small,
        tasks=[replace(t, release=starts[t.id], deadline=starts[t.id]) for t in small.tasks],
    )
    fixed_brute = brute_force_unit(fixed_inst)
    interval = solve_interval_fixed(small, starts)

    tiny_milp = solve_milp(tiny, mode="completion", time_limit=30.0, mip_rel_gap=1e-6)
    tiny_brute = brute_force_tiny(tiny)

    dup_inst, dup_selected = demo_duplicate_task()
    dup_unique = len({tid for tid, _ in dup_selected})
    dup_milp = solve_milp(dup_inst, mode="completion", time_limit=10.0)

    gpu_inst, gpu_relaxed = demo_multi_gpu()
    gpu_milp = solve_milp(gpu_inst, mode="completion", time_limit=10.0)

    verification = {
        "unit": {
            "n_tasks": len(small.tasks),
            "mcmf_count": mcmf.count, "mcmf_weighted": mcmf.weighted,
            "mcmf_runtime_s": mcmf.runtime_s,
            "brute_count": bf["count"], "brute_weighted": bf["weighted"],
            "brute_runtime_s": bf["runtime_s"],
            "milp_count": milp_small.count, "milp_weighted": milp_small.weighted,
            "match": (mcmf.count == bf["count"] == milp_small.count
                      and mcmf.weighted == bf["weighted"] == milp_small.weighted),
        },
        "fixed_start": {
            "interval_count": interval.count, "interval_weighted": interval.weighted,
            "brute_count": fixed_brute["count"], "brute_weighted": fixed_brute["weighted"],
            "match": (interval.count == fixed_brute["count"]
                      and interval.weighted == fixed_brute["weighted"]),
            "starts": starts,
        },
        "tiny_milp": {
            "n_tasks": len(tiny.tasks),
            "milp_count": tiny_milp.count, "milp_weighted": tiny_milp.weighted,
            "brute_count": tiny_brute["count"], "brute_weighted": tiny_brute["weighted"],
            "brute_nodes": tiny_brute["nodes_visited"],
            "match": (tiny_milp.count == tiny_brute["count"]
                      and tiny_milp.weighted == tiny_brute["weighted"]),
        },
        "duplicate_counterexample": {
            "selected_arcs": dup_selected, "arc_count": len(dup_selected),
            "unique_tasks": dup_unique, "milp_count": dup_milp.count,
            "description": "同一任务在 start=0 和 start=1 各被流选中一次",
        },
        "multi_gpu_counterexample": {
            "relaxed_count": gpu_relaxed, "milp_count": gpu_milp.count,
            "n_tasks": len(gpu_inst.tasks),
            "description": "两个 g=2 任务被当作 1 个 GPU 单位，松弛流排入 2 个，真实最多 1 个",
        },
    }
    rows = [
        {"item": "unit_mcmf", "count": mcmf.count, "weighted": mcmf.weighted},
        {"item": "unit_bruteforce", "count": bf["count"], "weighted": bf["weighted"]},
        {"item": "unit_milp", "count": milp_small.count, "weighted": milp_small.weighted},
        {"item": "fixed_interval", "count": interval.count, "weighted": interval.weighted},
        {"item": "fixed_bruteforce", "count": fixed_brute["count"], "weighted": fixed_brute["weighted"]},
        {"item": "tiny_milp", "count": tiny_milp.count, "weighted": tiny_milp.weighted},
        {"item": "tiny_bruteforce", "count": tiny_brute["count"], "weighted": tiny_brute["weighted"]},
        {"item": "dup_relaxed_arcs", "count": len(dup_selected), "weighted": np.nan},
        {"item": "dup_milp", "count": dup_milp.count, "weighted": np.nan},
        {"item": "gpu_relaxed", "count": gpu_relaxed, "weighted": np.nan},
        {"item": "gpu_milp", "count": gpu_milp.count, "weighted": np.nan},
    ]
    pd.DataFrame(rows).to_csv(RESULTS / "verification.csv", index=False, encoding="utf-8-sig")
    with open(RESULTS / "verification.json", "w", encoding="utf-8") as f:
        json.dump(verification, f, ensure_ascii=False, indent=2)
    for k in ("unit", "fixed_start", "tiny_milp"):
        logger.log(f"verification {k}: match={verification[k]['match']}")
    logger.log(f"counterexample duplicate: arcs={len(dup_selected)} unique_tasks={dup_unique}")
    logger.log(f"counterexample multi-GPU: relaxed={gpu_relaxed} milp={gpu_milp.count}")


def run_smoke(insts: dict[str, Instance], logger: RunLogger, args) -> None:
    """1 个 scheme × 1 个 algorithm 的 smoke test，必须在 2 分钟内完成。"""
    inst = insts["main"]
    rid = "smoke|main|MILP|completion|tier"
    t0 = time.time()
    row, _ = _run_milp(logger, inst, rid, "smoke", "tier", "completion", 60.0)
    elapsed = time.time() - t0
    if row is None:
        logger.log("SMOKE FAILED（见 ERROR 行）")
        return
    ok = row["status"] in ("OPTIMAL", "TIME_LIMIT") and row["checker_ok"] and row["count"] > 0
    logger.log(f"SMOKE {'PASS' if ok else 'FAIL'} elapsed={elapsed:.1f}s "
               f"count={row['count']}/{len(inst.tasks)} gap={row['mip_gap']:.4g} "
               f"checker={row['checker_ok']}")
    if elapsed > 120:
        logger.log("警告：smoke test 超过 120 秒")



def build_summary(insts: dict[str, Instance]) -> dict:
    rows = _read_runs()
    summary: dict = {
        "instances": {k: summarize(v) for k, v in insts.items()},
        "runs": rows,
    }

    def pick(exp: str) -> list[dict]:
        return [r for r in rows if r.get("experiment") == exp]

    main_rows = pick("main")
    summary["main"] = main_rows[0] if main_rows else {}
    for exp in ("priority", "tightness", "energy", "peak"):
        summary[exp] = pick(exp)
    summary["algorithms"] = pick("algorithms")
    summary["algorithm_comparison"] = [r for r in rows
                                       if r.get("experiment") in ("main", "algorithms")]
    vp = RESULTS / "verification.json"
    if vp.exists():
        summary["verification"] = json.loads(vp.read_text(encoding="utf-8"))
    summary["generated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=float),
                       encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all",
                        choices=["all", "smoke", "main", "priority", "tightness",
                                 "energy", "peak", "algorithms", "verification"])
    parser.add_argument("--scheme", default="uniform,tier,pressure",
                        help="priority 阶段运行的权重方案，逗号分隔")
    parser.add_argument("--algo", default="milp,greedy,mcmf",
                        help="algorithms 阶段运行的算法，逗号分隔")
    parser.add_argument("--no-resume", action="store_true", help="忽略已完成的 run")
    args = parser.parse_args()
    args.schemes = [s.strip() for s in args.scheme.split(",") if s.strip()]
    args.algos = [s.strip() for s in args.algo.split(",") if s.strip()]

    ensure_dirs()
    logger = RunLogger()
    if args.no_resume:
        logger.completed = set()

    insts = ensure_all()
    logger.log(f"算例: main={len(insts['main'].tasks)} 任务, "
               f"large={len(insts['large'].tasks)} 任务, "
               f"small={len(insts['small'].tasks)} 任务")

    stages = {
        "main": run_main,
        "priority": run_priority,
        "tightness": run_tightness,
        "energy": run_energy,
        "peak": run_peak,
        "algorithms": run_algorithms,
        "verification": run_verification,
    }

    if args.stage == "smoke":
        run_smoke(insts, logger, args)
        build_summary(insts)
        return

    todo = list(stages.items()) if args.stage == "all" else [(args.stage, stages[args.stage])]
    for name, fn in todo:
        t0 = time.time()
        logger.log(f"===== STAGE {name} START =====")
        fn(insts, logger, args)
        build_summary(insts)
        logger.log(f"===== STAGE {name} DONE {time.time() - t0:.1f}s =====")
    refresh_csv()
    logger.log(f"全部完成，结果见 {RESULTS}")


if __name__ == "__main__":
    main()
