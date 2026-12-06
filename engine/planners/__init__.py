"""交易计划构建层。

计划构建器负责把筛选器输出的确定性 setup 转换成 TradePlan，
不负责行情筛选、撮合或报告统计。不同交易风格使用独立构建器。
"""

from cryptokolagent.strategies.swing.trade_planner import build_swing_plan

__all__ = ["build_swing_plan"]