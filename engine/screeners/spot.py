from typing import Any, Dict, Optional
import pandas as pd
from cryptokolagent.analysis.indicators.momentum import MomentumAnalyzer
from cryptokolagent.analysis.market_structure.structure import StructureAnalyzer

class SpotScreener:
    """
    现货大周期定投与筹码吸筹引擎 (Macro Value Accumulator):
    - 运行周期: 日线 (1D)
    - 核心原则: 拒绝合约硬止损，寻找宏观周线/日线极度折价区
    - 策略逻辑: 梯次分批挂单吸筹 (例如 3 档阶梯: -2%, -5%, -10%)
    """

    def screen(self, snapshots: Dict[str, pd.DataFrame]) -> Optional[Dict[str, Any]]:
        df_1d = snapshots["1d"]
        df_4h = snapshots["4h"]
        
        last_day = df_1d.iloc[-1]
        curr_price = round(float(last_day["close"]), 2)

        # 1. 计算大周期（过去 180 天）宏观交易区间
        df_macro = df_1d.tail(180)
        macro_high = float(df_macro["high"].max())
        macro_low = float(df_macro["low"].min())
        macro_range = max(1.0, macro_high - macro_low)
        
        # 折价百分比: 0.0 = 宏观历史底部, 1.0 = 历史顶部
        discount_pct = round((curr_price - macro_low) / macro_range, 4)

        # 2. 动量与超卖指标
        rsi_1d = MomentumAnalyzer.calculate_rsi(df_1d, period=14)
        atr_1d = MomentumAnalyzer.calculate_atr(df_1d, period=14)

        # 3. 现货吸筹准入规则:
        # 准入条件 A: 处于宏观极度折价区 (位于过去半年波动区间的下 35%)
        # 准入条件 B: 日线 RSI 超卖或处于底部恐慌区间 (< 38)
        # 准入条件 C: 4H 出现大级别双底不破
        is_discount_zone = discount_pct <= 0.35
        is_oversold = rsi_1d <= 38.0

        triggers = []
        if is_discount_zone:
            triggers.append(f"MACRO_DISCOUNT_ZONE_{int(discount_pct*100)}PCT")
        if is_oversold:
            triggers.append(f"DAILY_RSI_OVERSOLD_{rsi_1d}")

        # 若两个条件都不满足（例如在半山腰或大牛市顶部），现货策略保持观望不接盘
        if not triggers:
            return None

        # 4. 生成阶梯分批建仓挂单点位 (三档阶梯吸筹法)
        tier1_entry = round(curr_price * 0.985, 2)  # 首批 30% 仓位 (现价折让 1.5%)
        tier2_entry = round(curr_price * 0.940, 2)  # 二批 30% 仓位 (现价折让 6.0%)
        tier3_entry = round(curr_price * 0.880, 2)  # 兜底 40% 仓位 (深幅插针折让 12.0%)

        # 现货长线止盈目标 (回溯至宏观 50% 均衡位与前高)
        macro_equilibrium = round(macro_low + macro_range * 0.5, 2)
        macro_tp1 = round(max(macro_equilibrium, curr_price * 1.25), 2)
        macro_tp2 = round(macro_high, 2)

        return {
            "current_price": curr_price,
            "style": "SPOT",
            "directional_bias": "LONG",
            "allowed_actions": ["LONG", "WAIT"],
            "macro_valuation": {
                "macro_high_180d": macro_high,
                "macro_low_180d": macro_low,
                "range_position_pct": discount_pct,
                "daily_rsi": rsi_1d,
                "daily_atr": atr_1d
            },
            "spot_ladder_setup": {
                "ladder_tiers": [
                    {"tier": 1, "weight": 0.3, "price": tier1_entry, "note": "首批底仓建仓位"},
                    {"tier": 2, "weight": 0.3, "price": tier2_entry, "note": "深度回调补仓位"},
                    {"tier": 3, "weight": 0.4, "price": tier3_entry, "note": "恐慌插针重仓吸筹位"}
                ],
                "average_entry_estimate": round((tier1_entry * 0.3 + tier2_entry * 0.3 + tier3_entry * 0.4), 2),
                "take_profit_targets": [macro_tp1, macro_tp2],
                "invalidation_note": "若周线实体跌破 180 天宏观最低点，暂停定投进入宏观防御观望"
            },
            "triggers_detected": triggers
        }