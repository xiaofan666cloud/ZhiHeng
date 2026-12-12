"""把 results/ 下的 CSV 汇总为一个 Excel 工作簿，便于查看。"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

SHEETS = [
    ("main_result.csv", "主算例"),
    ("priority_strategies.csv", "优先级策略"),
    ("tightness_sensitivity.csv", "截止灵敏度"),
    ("energy_sensitivity.csv", "能耗灵敏度"),
    ("peak_sensitivity.csv", "峰值灵敏度"),
    ("algorithm_comparison.csv", "算法对比"),
    ("verification.csv", "穷举验证"),
    ("all_runs.csv", "全部run"),
]


def main() -> None:
    out = RESULTS / "结果汇总.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        for fname, sheet in SHEETS:
            p = RESULTS / fname
            if not p.exists():
                continue
            df = pd.read_csv(p, encoding="utf-8-sig")
            df.to_excel(writer, sheet_name=sheet[:31], index=False)
    print("saved", out)


if __name__ == "__main__":
    main()
