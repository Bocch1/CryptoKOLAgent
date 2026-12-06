# engine/screener.py

"""Deprecated legacy screening entry point.

历史版本中的调用链：

    SetupScreener
        ├── IntradayScreener
        ├── SwingScreener
        └── SpotScreener

曾经允许调用方直接获得 setup/context，并在其后继续构造交易计划。

这条路径已经废弃。

最新架构要求所有公开交易建议必须经过：

    Market Data
        ↓
    Strategy Candidate Engine
        ↓
    Evidence Scorer
        ↓
    Trade Planner
        ↓
    RecommendationEngine
        ↓
    RecommendationResult

因此：

- CLI 不得调用 SetupScreener；
- Web 不得调用 SetupScreener；
- Runtime 不得调用 SetupScreener；
- Backtest 不得调用 SetupScreener；
- Diagnose 不得调用 SetupScreener；
- Brain 不得调用 SetupScreener。

Swing 内部 Candidate Engine 位于：

    engine.screeners.swing.SwingScreener

但它只能被 RecommendationEngine 作为内部组件使用。

本文件只保留一个 fail-fast compatibility symbol，
用于尽早发现尚未迁移的旧调用方。

严禁重新在此文件加入：

- style router；
- include_watch；
- deterministic_trade_setup；
- market_context；
- signal_state；
- RR gate；
- failed-zone feedback；
- Planner 调用；
- Recommendation state 生成。
"""

from __future__ import annotations


_DEPRECATION_MESSAGE = (
    "engine.screener.SetupScreener 已被移除。"
    "公开推荐必须通过 "
    "engine.recommendation_engine.RecommendationEngine。"
    "Swing Candidate 检测属于 RecommendationEngine 内部流程，"
    "不得通过旧 SetupScreener 路径直接调用。"
)


class SetupScreener:
    """Fail-fast legacy compatibility sentinel.

    这个类故意不能实例化。

    保留名称的唯一目的，是让尚未迁移的旧代码得到清晰错误，
    而不是 ImportError 或更危险的静默旧逻辑回退。
    """

    def __init__(
        self,
        *args,
        **kwargs,
    ) -> None:
        del args
        del kwargs

        raise RuntimeError(
            _DEPRECATION_MESSAGE
        )


__all__ = [
    "SetupScreener",
]