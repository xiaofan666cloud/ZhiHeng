"""智算中心训练任务算力调度建模项目。

模块：
- instance：算例数据类与生成器
- checker：独立可行性校验器
- metrics：统一指标计算
- milp：时间索引多 GPU 精确 MILP（主模型）
- mcmf：时间扩展网络最小费用流（精确特例/松弛）
- greedy：贪心基线
- exhaustive：小算例穷举验证
- experiments：实验运行入口
- plots：绘图
- report：中文 Word 报告生成
"""
