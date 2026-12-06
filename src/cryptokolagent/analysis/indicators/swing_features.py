"""无未来数据的多周期 Swing 特征计算器。

本模块只计算客观特征，不决定是否下单。Swing 筛选器可以使用它得到：

* 1W / 1D / 4H 趋势、波动和效率；
* 已由右侧 K 线确认的 swing high / swing low；
* BOS / MSS 所需的结构位；
* 基于最近确认波段的 Fibonacci 回撤与扩展；
* 前日、前周和局部等高低点流动性；
* 未缓解 FVG 与 Order Block。

所有特征只使用传入 DataFrame 中已经结束的 K 线。分形拐点需要右侧 K 线
确认，因此最后 right 根 K 线不会被当作已确认拐点，避免回测偷看未来。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


REQUIRED_OHLC = ("open", "high", "low", "close")
SWING_FEATURE_VERSION = "swing-features-2026-10-v6"


@dataclass(frozen=True)
class SwingFeatureConfig:
    """波段特征的低复杂度默认参数。"""

    atr_period: int = 14
    ema_fast: int = 20
    ema_slow: int = 50
    ema_anchor: int = 200
    adx_period: int = 14

    swing_left: int = 3
    swing_right: int = 2
    min_swing_prominence_atr: float = 0.5

    fvg_min_gap_pct: float = 0.001
    order_block_body_atr: float = 1.25
    liquidity_tolerance_atr: float = 0.12

    slope_lookback: int = 5
    efficiency_lookback: int = 20

    # 市场状态只用于描述当前环境和证据，不直接生成交易方向。
    # 阈值均以当前周期的 ATR/ADX 归一化，避免把价格绝对值写进策略。
    adx_trend_threshold: float = 18.0
    adx_strong_threshold: float = 25.0
    trend_slope_threshold_atr: float = 0.10
    efficiency_trend_threshold: float = 0.32
    atr_low_ratio: float = 0.75
    atr_high_ratio: float = 1.50


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return float(default)

    return result if math.isfinite(result) else float(default)


def _round(value: Any, digits: int = 6) -> float:
    return round(_finite(value), digits)


def _timestamp(df: pd.DataFrame, index: int) -> str:
    if "datetime" in df.columns:
        return str(df.iloc[index]["datetime"])

    return str(df.index[index])


def normalize_ohlcv(
    df: Optional[pd.DataFrame],
    minimum_bars: int = 1,
) -> Optional[pd.DataFrame]:
    """复制并校验 OHLC 数据，不修改调用方 DataFrame。"""

    if df is None or df.empty:
        return None

    missing = [
        column
        for column in REQUIRED_OHLC
        if column not in df.columns
    ]

    if missing:
        return None

    result = df.copy()

    for column in REQUIRED_OHLC:
        result[column] = pd.to_numeric(
            result[column],
            errors="coerce",
        )

    if "datetime" in result.columns:
        result["datetime"] = pd.to_datetime(
            result["datetime"],
            errors="coerce",
            utc=True,
        )
        result["datetime"] = result["datetime"].dt.tz_convert(None)

    result = result.dropna(
        subset=list(REQUIRED_OHLC),
    ).copy()

    if "datetime" in result.columns:
        result = result.dropna(
            subset=["datetime"],
        ).sort_values("datetime")
    else:
        result = result.sort_index()

    result = result.reset_index(drop=True)

    if len(result) < max(int(minimum_bars), 1):
        return None

    high = result["high"].to_numpy(dtype=float)
    low = result["low"].to_numpy(dtype=float)
    open_ = result["open"].to_numpy(dtype=float)
    close = result["close"].to_numpy(dtype=float)

    valid = (
        np.isfinite(high)
        & np.isfinite(low)
        & np.isfinite(open_)
        & np.isfinite(close)
        & (high >= low)
        & (high >= open_)
        & (high >= close)
        & (low <= open_)
        & (low <= close)
    )

    if not bool(valid.all()):
        return None

    return result


def true_range(df: pd.DataFrame) -> pd.Series:
    """Wilder True Range。"""

    previous_close = df["close"].shift(1)

    ranges = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - previous_close).abs(),
            (df["low"] - previous_close).abs(),
        ],
        axis=1,
    )

    return ranges.max(axis=1).fillna(
        df["high"] - df["low"],
    )


def atr_series(
    df: pd.DataFrame,
    period: int = 14,
) -> pd.Series:
    period = max(int(period), 1)

    tr = true_range(df)

    return tr.ewm(
        alpha=1.0 / period,
        adjust=False,
        min_periods=period,
    ).mean()


def ema_series(
    df: pd.DataFrame,
    period: int,
) -> pd.Series:
    return df["close"].ewm(
        span=max(int(period), 1),
        adjust=False,
        min_periods=1,
    ).mean()


def rsi_series(
    df: pd.DataFrame,
    period: int = 14,
) -> pd.Series:
    period = max(int(period), 1)

    delta = df["close"].diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    average_gain = gain.ewm(
        alpha=1.0 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    average_loss = loss.ewm(
        alpha=1.0 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    relative_strength = average_gain / average_loss.replace(
        0.0,
        np.nan,
    )

    rsi = 100.0 - (
        100.0 / (1.0 + relative_strength)
    )

    no_loss = (average_loss <= 0) & (average_gain > 0)
    no_gain = (average_gain <= 0) & (average_loss > 0)
    flat = (average_gain <= 0) & (average_loss <= 0)

    rsi = rsi.where(~no_loss, 100.0)
    rsi = rsi.where(~no_gain, 0.0)
    rsi = rsi.where(~flat, 50.0)

    return rsi.fillna(50.0)


def adx_components(
    df: pd.DataFrame,
    period: int = 14,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """返回 ADX、+DI、-DI。"""

    period = max(int(period), 1)

    high = df["high"]
    low = df["low"]

    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = up_move.where(
        (up_move > down_move) & (up_move > 0.0),
        0.0,
    )

    minus_dm = down_move.where(
        (down_move > up_move) & (down_move > 0.0),
        0.0,
    )

    tr = true_range(df)

    atr = tr.ewm(
        alpha=1.0 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    plus_dm_smoothed = plus_dm.ewm(
        alpha=1.0 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    minus_dm_smoothed = minus_dm.ewm(
        alpha=1.0 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    plus_di = 100.0 * plus_dm_smoothed / atr.replace(
        0.0,
        np.nan,
    )

    minus_di = 100.0 * minus_dm_smoothed / atr.replace(
        0.0,
        np.nan,
    )

    denominator = (plus_di + minus_di).replace(
        0.0,
        np.nan,
    )

    dx = 100.0 * (plus_di - minus_di).abs() / denominator

    adx = dx.ewm(
        alpha=1.0 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    return (
        adx.fillna(0.0),
        plus_di.fillna(0.0),
        minus_di.fillna(0.0),
    )


def efficiency_ratio(
    df: pd.DataFrame,
    lookback: int = 20,
) -> float:
    """净位移与路径总长度之比。"""

    lookback = max(int(lookback), 2)

    if len(df) <= lookback:
        return 0.0

    closes = df["close"].astype(float)
    window = closes.iloc[-lookback - 1 :]

    net_move = abs(
        float(window.iloc[-1] - window.iloc[0])
    )

    path = float(
        window.diff().abs().sum()
    )

    if path <= 0:
        return 0.0

    return _round(net_move / path, 6)


def _slope_in_atr(
    series: pd.Series,
    atr: pd.Series,
    lookback: int,
) -> float:
    lookback = max(int(lookback), 1)

    if len(series) <= lookback:
        return 0.0

    difference = float(
        series.iloc[-1]
        - series.iloc[-1 - lookback]
    )

    atr_value = _finite(
        atr.iloc[-1]
    )

    if atr_value <= 0:
        return 0.0

    return _round(
        difference / atr_value,
        6,
    )


def confirmed_swing_points(
    df: pd.DataFrame,
    *,
    left: int = 3,
    right: int = 2,
    min_prominence_atr: float = 0.5,
    atr_period: int = 14,
) -> Tuple[
    List[Dict[str, Any]],
    List[Dict[str, Any]],
]:
    """识别已经由右侧 K 线确认的 swing high 和 swing low。"""

    normalized = normalize_ohlcv(df)

    if normalized is None:
        return [], []

    left = max(int(left), 1)
    right = max(int(right), 1)
    prominence = max(
        _finite(min_prominence_atr),
        0.0,
    )

    if len(normalized) < left + right + 2:
        return [], []

    highs = normalized["high"].to_numpy(
        dtype=float,
    )

    lows = normalized["low"].to_numpy(
        dtype=float,
    )

    atr = atr_series(
        normalized,
        atr_period,
    )

    swing_highs: List[Dict[str, Any]] = []
    swing_lows: List[Dict[str, Any]] = []

    # 最后一个可确认候选点为 n - right - 1。
    for index in range(
        left,
        len(normalized) - right,
    ):
        left_highs = highs[index - left : index]
        right_highs = highs[
            index + 1 : index + right + 1
        ]

        left_lows = lows[index - left : index]
        right_lows = lows[
            index + 1 : index + right + 1
        ]

        current_high = highs[index]
        current_low = lows[index]
        atr_value = _finite(
            atr.iloc[index]
        )

        if (
            np.all(current_high > left_highs)
            and np.all(current_high >= right_highs)
        ):
            local_low = float(
                np.min(
                    lows[
                        index - left : index + right + 1
                    ]
                )
            )

            distance = current_high - local_low
            threshold = atr_value * prominence

            if atr_value > 0 and distance >= threshold:
                swing_highs.append(
                    {
                        "index": int(index),
                        "price": _round(
                            current_high,
                            8,
                        ),
                        "datetime": _timestamp(
                            normalized,
                            index,
                        ),
                        "atr": _round(
                            atr_value,
                            8,
                        ),
                        "prominence": _round(
                            distance,
                            8,
                        ),
                        "confirmed_at_index": int(
                            index + right
                        ),
                        "confirmed_at": _timestamp(
                            normalized,
                            index + right,
                        ),
                        "known_at_index": int(
                            index + right
                        ),
                        "known_at": _timestamp(
                            normalized,
                            index + right,
                        ),
                    }
                )

        if (
            np.all(current_low < left_lows)
            and np.all(current_low <= right_lows)
        ):
            local_high = float(
                np.max(
                    highs[
                        index - left : index + right + 1
                    ]
                )
            )

            distance = local_high - current_low
            threshold = atr_value * prominence

            if atr_value > 0 and distance >= threshold:
                swing_lows.append(
                    {
                        "index": int(index),
                        "price": _round(
                            current_low,
                            8,
                        ),
                        "datetime": _timestamp(
                            normalized,
                            index,
                        ),
                        "atr": _round(
                            atr_value,
                            8,
                        ),
                        "prominence": _round(
                            distance,
                            8,
                        ),
                        "confirmed_at_index": int(
                            index + right
                        ),
                        "confirmed_at": _timestamp(
                            normalized,
                            index + right,
                        ),
                        "known_at_index": int(
                            index + right
                        ),
                        "known_at": _timestamp(
                            normalized,
                            index + right,
                        ),
                    }
                )

    return swing_highs, swing_lows


def _empty_market_state() -> Dict[str, Any]:
    """Return a fixed-shape, decision-free market-state fact bundle."""

    return {
        "valid": False,
        "structure_regime": "UNKNOWN",
        "direction": "NEUTRAL",
        "trend_strength": 0.0,
        "range_strength": 0.0,
        "transition_score": 0.0,
        "volatility_regime": "UNKNOWN",
        "volatility_percentile": 0.5,
        "compression_score": 0.0,
        "expansion_score": 0.0,
        "adx": 0.0,
        "atr_ratio": None,
        "efficiency": 0.0,
        "evidence": ["MARKET_STATE_UNAVAILABLE"],
    }


def classify_market_state(
    snapshot: Dict[str, Any],
    *,
    config: Optional[SwingFeatureConfig] = None,
) -> Dict[str, Any]:
    """Classify structure and volatility as orthogonal market facts.

    This function never decides whether a trade should be taken. Direction is
    descriptive market direction only; volatility is explicitly non-directional.
    """

    cfg = config or SwingFeatureConfig()

    if not isinstance(snapshot, dict) or not snapshot.get("valid"):
        return _empty_market_state()

    close = _finite(snapshot.get("close"))
    fast = _finite(snapshot.get("ema_fast"))
    slow = _finite(snapshot.get("ema_slow"))
    anchor = _finite(snapshot.get("ema_anchor"))
    fast_slope = _finite(snapshot.get("ema_fast_slope_atr"))
    slow_slope = _finite(snapshot.get("ema_slow_slope_atr"))
    adx = max(_finite(snapshot.get("adx")), 0.0)
    plus_di = max(_finite(snapshot.get("plus_di")), 0.0)
    minus_di = max(_finite(snapshot.get("minus_di")), 0.0)
    efficiency = _clamp_efficiency(snapshot.get("efficiency"))

    raw_atr_ratio = snapshot.get("atr_ratio")
    atr_ratio = (
        _finite(raw_atr_ratio)
        if raw_atr_ratio is not None
        else None
    )

    last_high = snapshot.get("last_swing_high")
    previous_high = snapshot.get("previous_swing_high")
    last_low = snapshot.get("last_swing_low")
    previous_low = snapshot.get("previous_swing_low")

    higher_high = bool(
        last_high
        and previous_high
        and _finite(last_high.get("price"))
        > _finite(previous_high.get("price"))
    )
    higher_low = bool(
        last_low
        and previous_low
        and _finite(last_low.get("price"))
        > _finite(previous_low.get("price"))
    )
    lower_high = bool(
        last_high
        and previous_high
        and _finite(last_high.get("price"))
        < _finite(previous_high.get("price"))
    )
    lower_low = bool(
        last_low
        and previous_low
        and _finite(last_low.get("price"))
        < _finite(previous_low.get("price"))
    )

    bullish_structure = bool(
        snapshot.get("bullish_bos_level") is not None
        or (higher_high and higher_low)
    )
    bearish_structure = bool(
        snapshot.get("bearish_bos_level") is not None
        or (lower_high and lower_low)
    )

    slope_threshold = max(
        _finite(cfg.trend_slope_threshold_atr),
        1e-9,
    )
    adx_threshold = max(
        _finite(cfg.adx_trend_threshold),
        1.0,
    )
    strong_adx = max(
        _finite(cfg.adx_strong_threshold),
        adx_threshold + 1.0,
    )
    efficiency_threshold = max(
        _finite(cfg.efficiency_trend_threshold),
        1e-9,
    )

    bullish_ema = bool(
        close > fast > slow
        and fast_slope >= slope_threshold
        and slow_slope >= 0.0
        and (anchor <= 0 or close >= anchor)
    )
    bearish_ema = bool(
        close < fast < slow
        and fast_slope <= -slope_threshold
        and slow_slope <= 0.0
        and (anchor <= 0 or close <= anchor)
    )

    bullish_flow = bool(
        plus_di > minus_di
        and adx >= adx_threshold
    )
    bearish_flow = bool(
        minus_di > plus_di
        and adx >= adx_threshold
    )

    bullish_votes = (
        int(bullish_structure)
        + int(bullish_ema)
        + int(bullish_flow)
    )
    bearish_votes = (
        int(bearish_structure)
        + int(bearish_ema)
        + int(bearish_flow)
    )

    adx_strength = _clamp_efficiency(
        (adx - 10.0) / max(strong_adx - 10.0, 1.0)
    )
    efficiency_strength = _clamp_efficiency(
        efficiency / max(efficiency_threshold, 1e-9)
    )
    slope_strength = _clamp_efficiency(
        max(abs(fast_slope), abs(slow_slope))
        / max(slope_threshold * 4.0, 1e-9)
    )
    directional_consensus = (
        max(bullish_votes, bearish_votes) / 3.0
    )

    trend_strength = _clamp_efficiency(
        0.35 * adx_strength
        + 0.25 * min(efficiency_strength, 1.0)
        + 0.20 * slope_strength
        + 0.20 * directional_consensus
    )

    low_adx = 1.0 - _clamp_efficiency(
        adx / max(adx_threshold, 1.0)
    )
    low_efficiency = 1.0 - efficiency
    flat_slope = 1.0 - _clamp_efficiency(
        max(abs(fast_slope), abs(slow_slope))
        / max(slope_threshold * 2.0, 1e-9)
    )
    balanced_direction = 1.0 - abs(
        bullish_votes - bearish_votes
    ) / 3.0
    range_strength = _clamp_efficiency(
        0.30 * low_adx
        + 0.30 * low_efficiency
        + 0.20 * flat_slope
        + 0.20 * balanced_direction
    )

    conflicting_structure = float(
        bullish_structure and bearish_structure
    )
    ema_structure_disagreement = float(
        (bullish_ema and bearish_structure)
        or (bearish_ema and bullish_structure)
    )
    directional_uncertainty = (
        1.0 - abs(bullish_votes - bearish_votes) / 3.0
    )
    intermediate_trend = (
        1.0 - abs(trend_strength - range_strength)
    )
    transition_score = _clamp_efficiency(
        0.30 * conflicting_structure
        + 0.25 * ema_structure_disagreement
        + 0.25 * directional_uncertainty
        + 0.20 * intermediate_trend
    )

    if bullish_votes > bearish_votes:
        direction = "LONG"
    elif bearish_votes > bullish_votes:
        direction = "SHORT"
    else:
        direction = "NEUTRAL"

    if (
        direction != "NEUTRAL"
        and trend_strength >= 0.58
        and trend_strength >= range_strength + 0.08
        and transition_score < 0.65
    ):
        structure_regime = "TREND"
    elif (
        range_strength >= 0.58
        and range_strength >= trend_strength + 0.05
        and transition_score < 0.70
    ):
        structure_regime = "RANGE"
        direction = "NEUTRAL"
    else:
        structure_regime = "TRANSITION"

    if atr_ratio is None or atr_ratio <= 0:
        volatility_regime = "UNKNOWN"
        volatility_percentile = 0.5
        compression_score = 0.0
        expansion_score = 0.0
    else:
        low_ratio = max(_finite(cfg.atr_low_ratio), 1e-9)
        high_ratio = max(
            _finite(cfg.atr_high_ratio),
            low_ratio + 1e-9,
        )
        if atr_ratio < low_ratio:
            volatility_regime = "LOW"
        elif atr_ratio > high_ratio:
            volatility_regime = "HIGH"
        else:
            volatility_regime = "NORMAL"

        volatility_percentile = _clamp_efficiency(
            0.5 + 0.5 * math.tanh((atr_ratio - 1.0) * 1.75)
        )
        compression_score = _clamp_efficiency(
            (1.0 - atr_ratio) / max(1.0 - low_ratio, 1e-9)
        )
        expansion_score = _clamp_efficiency(
            (atr_ratio - 1.0) / max(high_ratio - 1.0, 1e-9)
        )

    evidence = [
        f"STRUCTURE_REGIME_{structure_regime}",
        f"MARKET_DIRECTION_{direction}",
        f"VOLATILITY_REGIME_{volatility_regime}",
    ]

    if bullish_structure:
        evidence.append("BULLISH_CONFIRMED_STRUCTURE")
    if bearish_structure:
        evidence.append("BEARISH_CONFIRMED_STRUCTURE")
    if adx >= strong_adx:
        evidence.append("ADX_STRONG")
    elif adx >= adx_threshold:
        evidence.append("ADX_TRENDING")
    else:
        evidence.append("ADX_WEAK")

    return {
        "valid": True,
        "structure_regime": structure_regime,
        "direction": direction,
        "trend_strength": round(trend_strength, 6),
        "range_strength": round(range_strength, 6),
        "transition_score": round(transition_score, 6),
        "volatility_regime": volatility_regime,
        "volatility_percentile": round(volatility_percentile, 6),
        "compression_score": round(compression_score, 6),
        "expansion_score": round(expansion_score, 6),
        "adx": round(adx, 6),
        "atr_ratio": (
            round(atr_ratio, 6)
            if atr_ratio is not None
            else None
        ),
        "efficiency": round(efficiency, 6),
        "evidence": evidence,
    }


def _clamp_efficiency(value: Any) -> float:
    """将效率/强度类指标限制在 0 到 1。"""

    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0

    if not math.isfinite(number):
        return 0.0

    return min(max(number, 0.0), 1.0)


def structure_snapshot(
    df: pd.DataFrame,
    *,
    config: Optional[SwingFeatureConfig] = None,
) -> Dict[str, Any]:
    """返回一个周期的趋势、波动和已确认结构。"""

    cfg = config or SwingFeatureConfig()
    normalized = normalize_ohlcv(df)

    empty = {
        "valid": False,
        "bars": 0,
        "trend": "UNKNOWN",
        "close": None,
        "atr": None,
        "atr_percent": None,
        "atr_ratio": None,
        "ema_fast": None,
        "ema_slow": None,
        "ema_anchor": None,
        "ema_fast_slope_atr": 0.0,
        "ema_slow_slope_atr": 0.0,
        "adx": 0.0,
        "plus_di": 0.0,
        "minus_di": 0.0,
        "rsi": 50.0,
        "efficiency": 0.0,
        "swing_highs": [],
        "swing_lows": [],
        "last_swing_high": None,
        "previous_swing_high": None,
        "last_swing_low": None,
        "previous_swing_low": None,
        "bullish_bos_level": None,
        "bearish_bos_level": None,
        "structure_age_bars": None,
        "market_state": _empty_market_state(),
    }

    if normalized is None:
        return empty

    atr = atr_series(
        normalized,
        cfg.atr_period,
    )

    ema_fast = ema_series(
        normalized,
        cfg.ema_fast,
    )

    ema_slow = ema_series(
        normalized,
        cfg.ema_slow,
    )

    ema_anchor = ema_series(
        normalized,
        cfg.ema_anchor,
    )

    adx, plus_di, minus_di = adx_components(
        normalized,
        cfg.adx_period,
    )

    rsi = rsi_series(
        normalized,
        cfg.adx_period,
    )

    swing_highs, swing_lows = confirmed_swing_points(
        normalized,
        left=cfg.swing_left,
        right=cfg.swing_right,
        min_prominence_atr=cfg.min_swing_prominence_atr,
        atr_period=cfg.atr_period,
    )

    close = _finite(
        normalized["close"].iloc[-1]
    )

    atr_value = _finite(
        atr.iloc[-1]
    )

    fast_value = _finite(
        ema_fast.iloc[-1]
    )

    slow_value = _finite(
        ema_slow.iloc[-1]
    )

    anchor_value = _finite(
        ema_anchor.iloc[-1]
    )

    atr_mean = _finite(
        atr.rolling(
            max(cfg.atr_period * 3, 20),
            min_periods=max(cfg.atr_period, 2),
        ).mean().iloc[-1]
    )

    slope_index = max(
        0,
        len(ema_fast) - 1 - cfg.slope_lookback,
    )

    fast_slope = _finite(
        ema_fast.iloc[-1]
        - ema_fast.iloc[slope_index]
    )

    if (
        close > fast_value > slow_value
        and fast_slope > 0
    ):
        trend = "UP"
    elif (
        close < fast_value < slow_value
        and fast_slope < 0
    ):
        trend = "DOWN"
    else:
        trend = "RANGE"

    last_high = (
        swing_highs[-1]
        if swing_highs
        else None
    )

    previous_high = (
        swing_highs[-2]
        if len(swing_highs) >= 2
        else None
    )

    last_low = (
        swing_lows[-1]
        if swing_lows
        else None
    )

    previous_low = (
        swing_lows[-2]
        if len(swing_lows) >= 2
        else None
    )

    bullish_bos_level = (
        float(last_high["price"])
        if (
            last_high is not None
            and close > float(last_high["price"])
        )
        else None
    )

    bearish_bos_level = (
        float(last_low["price"])
        if (
            last_low is not None
            and close < float(last_low["price"])
        )
        else None
    )

    if bullish_bos_level is not None:
        trend = "BULLISH_BREAK"
    elif bearish_bos_level is not None:
        trend = "BEARISH_BREAK"
    elif (
        last_high
        and previous_high
        and last_low
        and previous_low
        and float(last_high["price"])
        > float(previous_high["price"])
        and float(last_low["price"])
        > float(previous_low["price"])
    ):
        trend = "UP"
    elif (
        last_high
        and previous_high
        and last_low
        and previous_low
        and float(last_high["price"])
        < float(previous_high["price"])
        and float(last_low["price"])
        < float(previous_low["price"])
    ):
        trend = "DOWN"

    structure_indices = [
        item["index"]
        for item in (last_high, last_low)
        if item is not None
    ]

    structure_age = (
        len(normalized) - 1 - max(structure_indices)
        if structure_indices
        else None
    )

    snapshot = {
        "valid": True,
        "bars": int(len(normalized)),
        "last_datetime": _timestamp(
            normalized,
            len(normalized) - 1,
        ),
        "trend": trend,
        "close": _round(
            close,
            8,
        ),
        "atr": _round(
            atr_value,
            8,
        ),
        "atr_percent": _round(
            atr_value / max(close, 1e-12),
            8,
        ),
        "atr_ratio": (
            _round(
                atr_value / atr_mean,
                8,
            )
            if atr_mean > 0
            else None
        ),
        "ema_fast": _round(
            fast_value,
            8,
        ),
        "ema_slow": _round(
            slow_value,
            8,
        ),
        "ema_anchor": _round(
            anchor_value,
            8,
        ),
        "ema_fast_slope_atr": _slope_in_atr(
            ema_fast,
            atr,
            cfg.slope_lookback,
        ),
        "ema_slow_slope_atr": _slope_in_atr(
            ema_slow,
            atr,
            cfg.slope_lookback,
        ),
        "adx": _round(
            adx.iloc[-1],
            6,
        ),
        "plus_di": _round(
            plus_di.iloc[-1],
            6,
        ),
        "minus_di": _round(
            minus_di.iloc[-1],
            6,
        ),
        "rsi": _round(
            rsi.iloc[-1],
            6,
        ),
        "efficiency": efficiency_ratio(
            normalized,
            cfg.efficiency_lookback,
        ),
        "swing_highs": swing_highs,
        "swing_lows": swing_lows,
        "last_swing_high": last_high,
        "previous_swing_high": previous_high,
        "last_swing_low": last_low,
        "previous_swing_low": previous_low,
        "bullish_bos_level": (
            _round(
                bullish_bos_level,
                8,
            )
            if bullish_bos_level is not None
            else None
        ),
        "bearish_bos_level": (
            _round(
                bearish_bos_level,
                8,
            )
            if bearish_bos_level is not None
            else None
        ),
        "structure_age_bars": structure_age,
    }

    snapshot["market_state"] = classify_market_state(
        snapshot,
        config=cfg,
    )

    return snapshot


def aggregate_weekly(
    daily_df: Optional[pd.DataFrame],
) -> Optional[pd.DataFrame]:
    """从已收盘日线生成周线。"""

    daily = normalize_ohlcv(daily_df)

    if (
        daily is None
        or "datetime" not in daily.columns
    ):
        return None

    indexed = daily.set_index("datetime")

    weekly = indexed.resample(
        "W-SUN",
        label="right",
        closed="right",
    ).agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
        }
    ).dropna().reset_index()

    if "volume" in daily.columns:
        volume = indexed["volume"].resample(
            "W-SUN",
            label="right",
            closed="right",
        ).sum()

        weekly["volume"] = volume.to_numpy()[
            : len(weekly)
        ]

    return normalize_ohlcv(weekly)


def previous_period_levels(
    daily_df: Optional[pd.DataFrame],
) -> Dict[str, Optional[float]]:
    """计算不包含当前日和当前周的前日、前周流动性。"""

    daily = normalize_ohlcv(daily_df)

    result: Dict[str, Optional[float]] = {
        "pdh": None,
        "pdl": None,
        "pdc": None,
        "pwh": None,
        "pwl": None,
        "pwc": None,
    }

    if daily is None or len(daily) < 2:
        return result

    previous_day = daily.iloc[-2]

    result["pdh"] = _round(
        previous_day["high"],
        8,
    )
    result["pdl"] = _round(
        previous_day["low"],
        8,
    )
    result["pdc"] = _round(
        previous_day["close"],
        8,
    )

    weekly = aggregate_weekly(daily)

    if weekly is not None and len(weekly) >= 2:
        previous_week = weekly.iloc[-2]

        result["pwh"] = _round(
            previous_week["high"],
            8,
        )
        result["pwl"] = _round(
            previous_week["low"],
            8,
        )
        result["pwc"] = _round(
            previous_week["close"],
            8,
        )

    return result


def _fib_levels(
    low: float,
    high: float,
    direction: str,
) -> Dict[str, float]:
    distance = max(
        high - low,
        0.0,
    )

    if distance <= 0:
        return {}

    if direction == "LONG":
        return {
            "0.000": _round(
                high,
                8,
            ),
            "0.382": _round(
                high - distance * 0.382,
                8,
            ),
            "0.500": _round(
                high - distance * 0.500,
                8,
            ),
            "0.618": _round(
                high - distance * 0.618,
                8,
            ),
            "0.705": _round(
                high - distance * 0.705,
                8,
            ),
            "0.786": _round(
                high - distance * 0.786,
                8,
            ),
            "1.000": _round(
                low,
                8,
            ),
            "1.272": _round(
                high + distance * 0.272,
                8,
            ),
            "1.618": _round(
                high + distance * 0.618,
                8,
            ),
        }

    return {
        "0.000": _round(
            low,
            8,
        ),
        "0.382": _round(
            low + distance * 0.382,
            8,
        ),
        "0.500": _round(
            low + distance * 0.500,
            8,
        ),
        "0.618": _round(
            low + distance * 0.618,
            8,
        ),
        "0.705": _round(
            low + distance * 0.705,
            8,
        ),
        "0.786": _round(
            low + distance * 0.786,
            8,
        ),
        "1.000": _round(
            high,
            8,
        ),
        "1.272": _round(
            low - distance * 0.272,
            8,
        ),
        "1.618": _round(
            low - distance * 0.618,
            8,
        ),
    }


def fibonacci_snapshot(
    df: pd.DataFrame,
    *,
    direction: Optional[str] = None,
    config: Optional[SwingFeatureConfig] = None,
) -> Dict[str, Any]:
    """从最近一组已确认的交替波段点构造 Fibonacci。"""

    cfg = config or SwingFeatureConfig()
    normalized = normalize_ohlcv(df)

    if normalized is None:
        return {
            "valid": False,
            "direction": None,
            "anchor_low": None,
            "anchor_high": None,
            "levels": {},
        }

    highs, lows = confirmed_swing_points(
        normalized,
        left=cfg.swing_left,
        right=cfg.swing_right,
        min_prominence_atr=cfg.min_swing_prominence_atr,
        atr_period=cfg.atr_period,
    )

    requested = str(
        direction or ""
    ).upper()

    if requested not in {
        "LONG",
        "SHORT",
    }:
        requested = ""

    candidates: List[
        Tuple[
            int,
            str,
            Dict[str, Any],
            Dict[str, Any],
        ]
    ] = []

    if requested in {
        "",
        "LONG",
    }:
        for high in highs:
            prior_lows = [
                low
                for low in lows
                if int(low["index"])
                < int(high["index"])
            ]

            if prior_lows:
                candidates.append(
                    (
                        int(high["index"]),
                        "LONG",
                        prior_lows[-1],
                        high,
                    )
                )

    if requested in {
        "",
        "SHORT",
    }:
        for low in lows:
            prior_highs = [
                high
                for high in highs
                if int(high["index"])
                < int(low["index"])
            ]

            if prior_highs:
                candidates.append(
                    (
                        int(low["index"]),
                        "SHORT",
                        prior_highs[-1],
                        low,
                    )
                )

    if not candidates:
        return {
            "valid": False,
            "direction": None,
            "anchor_low": None,
            "anchor_high": None,
            "levels": {},
        }

    _, selected_direction, first, second = max(
        candidates,
        key=lambda item: item[0],
    )

    if selected_direction == "LONG":
        anchor_low = first
        anchor_high = second
    else:
        anchor_high = first
        anchor_low = second

    low_price = float(
        anchor_low["price"]
    )
    high_price = float(
        anchor_high["price"]
    )

    levels = _fib_levels(
        low_price,
        high_price,
        selected_direction,
    )

    current_price = _finite(
        normalized["close"].iloc[-1]
    )

    retracement = (
        (
            high_price - current_price
        )
        / max(
            high_price - low_price,
            1e-12,
        )
        if selected_direction == "LONG"
        else (
            current_price - low_price
        )
        / max(
            high_price - low_price,
            1e-12,
        )
    )

    return {
        "valid": bool(levels),
        "direction": selected_direction,
        "anchor_low": anchor_low,
        "anchor_high": anchor_high,
        "current_price": _round(
            current_price,
            8,
        ),
        "retracement": _round(
            retracement,
            8,
        ),
        "levels": levels,
    }


def liquidity_pools(
    df: pd.DataFrame,
    *,
    config: Optional[SwingFeatureConfig] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """识别局部等高和等低流动性池。"""

    cfg = config or SwingFeatureConfig()
    normalized = normalize_ohlcv(df)

    if normalized is None:
        return {
            "buy_side": [],
            "sell_side": [],
        }

    atr = _finite(
        atr_series(
            normalized,
            cfg.atr_period,
        ).iloc[-1]
    )

    tolerance = max(
        atr * max(
            cfg.liquidity_tolerance_atr,
            0.0,
        ),
        _finite(
            normalized["close"].iloc[-1]
        ) * 0.0005,
    )

    highs = normalized["high"].astype(
        float
    ).tolist()

    lows = normalized["low"].astype(
        float
    ).tolist()

    def clusters(
        values: Sequence[float],
    ) -> List[Dict[str, Any]]:
        groups: List[
            List[Tuple[int, float]]
        ] = []

        for index, value in enumerate(values):
            placed = False

            for group in groups:
                center = sum(
                    item[1]
                    for item in group
                ) / len(group)

                if abs(value - center) <= tolerance:
                    group.append(
                        (
                            index,
                            value,
                        )
                    )
                    placed = True
                    break

            if not placed:
                groups.append(
                    [
                        (
                            index,
                            value,
                        )
                    ]
                )

        output = []

        for group in groups:
            if len(group) < 2:
                continue

            price = sum(
                item[1]
                for item in group
            ) / len(group)

            output.append(
                {
                    "price": _round(
                        price,
                        8,
                    ),
                    "touches": len(group),
                    "first_index": int(
                        group[0][0]
                    ),
                    "last_index": int(
                        group[-1][0]
                    ),
                    "distance_to_current": _round(
                        abs(
                            price
                            - _finite(
                                normalized[
                                    "close"
                                ].iloc[-1]
                            )
                        ),
                        8,
                    ),
                }
            )

        return sorted(
            output,
            key=lambda item: (
                item["touches"],
                item["last_index"],
            ),
            reverse=True,
        )[:5]

    return {
        "buy_side": clusters(highs),
        "sell_side": clusters(lows),
    }


def unmitigated_fvgs(
    df: pd.DataFrame,
    *,
    config: Optional[SwingFeatureConfig] = None,
) -> List[Dict[str, Any]]:
    """返回当前仍未被 CE 完全缓解的 FVG。"""

    cfg = config or SwingFeatureConfig()
    normalized = normalize_ohlcv(df)

    if (
        normalized is None
        or len(normalized) < 3
    ):
        return []

    result: List[
        Dict[str, Any]
    ] = []

    for index in range(
        2,
        len(normalized),
    ):
        first = normalized.iloc[index - 2]
        third = normalized.iloc[index]

        first_high = _finite(
            first["high"]
        )
        first_low = _finite(
            first["low"]
        )
        third_high = _finite(
            third["high"]
        )
        third_low = _finite(
            third["low"]
        )

        candidate: Optional[
            Dict[str, Any]
        ] = None

        if third_low > first_high:
            gap = third_low - first_high
            gap_pct = gap / max(
                abs(first_high),
                1e-12,
            )

            if gap_pct >= max(
                cfg.fvg_min_gap_pct,
                0.0,
            ):
                bottom = first_high
                top = third_low

                candidate = {
                    "type": "BULLISH_FVG",
                    "bottom": _round(
                        bottom,
                        8,
                    ),
                    "top": _round(
                        top,
                        8,
                    ),
                    "ce_midpoint": _round(
                        (bottom + top) / 2.0,
                        8,
                    ),
                    "gap_pct": _round(
                        gap_pct,
                        8,
                    ),
                    "created_index": int(index),
                    "created_time": _timestamp(
                        normalized,
                        index,
                    ),
                }

        elif third_high < first_low:
            gap = first_low - third_high
            gap_pct = gap / max(
                abs(first_low),
                1e-12,
            )

            if gap_pct >= max(
                cfg.fvg_min_gap_pct,
                0.0,
            ):
                bottom = third_high
                top = first_low

                candidate = {
                    "type": "BEARISH_FVG",
                    "bottom": _round(
                        bottom,
                        8,
                    ),
                    "top": _round(
                        top,
                        8,
                    ),
                    "ce_midpoint": _round(
                        (bottom + top) / 2.0,
                        8,
                    ),
                    "gap_pct": _round(
                        gap_pct,
                        8,
                    ),
                    "created_index": int(index),
                    "created_time": _timestamp(
                        normalized,
                        index,
                    ),
                }

        if candidate is None:
            continue

        later = normalized.iloc[index + 1 :]
        ce = float(
            candidate["ce_midpoint"]
        )

        if candidate["type"] == "BULLISH_FVG":
            mitigated = (
                not later.empty
                and bool(
                    (
                        later["low"] <= ce
                    ).any()
                )
            )
        else:
            mitigated = (
                not later.empty
                and bool(
                    (
                        later["high"] >= ce
                    ).any()
                )
            )

        if mitigated:
            continue

        candidate["age_bars"] = int(
            len(normalized) - 1 - index
        )

        result.append(candidate)

    return result[-5:]


def order_blocks(
    df: pd.DataFrame,
    *,
    config: Optional[SwingFeatureConfig] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """识别由位移 K 线产生、且尚未被收盘价失效的订单块。"""

    cfg = config or SwingFeatureConfig()
    normalized = normalize_ohlcv(df)

    if (
        normalized is None
        or len(normalized) < 4
    ):
        return {
            "bullish": [],
            "bearish": [],
        }

    atr = atr_series(
        normalized,
        cfg.atr_period,
    )

    bullish: List[
        Dict[str, Any]
    ] = []

    bearish: List[
        Dict[str, Any]
    ] = []

    for index in range(
        1,
        len(normalized) - 1,
    ):
        origin = normalized.iloc[index - 1]
        displacement = normalized.iloc[index]

        origin_open = _finite(
            origin["open"]
        )
        origin_close = _finite(
            origin["close"]
        )
        displacement_open = _finite(
            displacement["open"]
        )
        displacement_close = _finite(
            displacement["close"]
        )

        displacement_body = abs(
            displacement_close - displacement_open
        )

        atr_value = _finite(
            atr.iloc[index]
        )

        if atr_value <= 0:
            continue

        later = normalized.iloc[index + 1 :]
        origin_high = _finite(
            origin["high"]
        )
        origin_low = _finite(
            origin["low"]
        )

        if (
            origin_close < origin_open
            and displacement_close > displacement_open
            and displacement_body
            >= atr_value * cfg.order_block_body_atr
            and displacement_close > origin_high
        ):
            invalidated = (
                not later.empty
                and bool(
                    (
                        later["close"]
                        < origin_low
                    ).any()
                )
            )

            if not invalidated:
                bullish.append(
                    {
                        "type": "BULLISH_OB",
                        "bottom": _round(
                            origin_low,
                            8,
                        ),
                        "top": _round(
                            origin_high,
                            8,
                        ),
                        "midpoint": _round(
                            (
                                origin_low
                                + origin_high
                            ) / 2.0,
                            8,
                        ),
                        "created_index": int(index),
                        "created_time": _timestamp(
                            normalized,
                            index,
                        ),
                        "displacement_atr": _round(
                            displacement_body
                            / atr_value,
                            8,
                        ),
                    }
                )

        if (
            origin_close > origin_open
            and displacement_close < displacement_open
            and displacement_body
            >= atr_value * cfg.order_block_body_atr
            and displacement_close < origin_low
        ):
            invalidated = (
                not later.empty
                and bool(
                    (
                        later["close"]
                        > origin_high
                    ).any()
                )
            )

            if not invalidated:
                bearish.append(
                    {
                        "type": "BEARISH_OB",
                        "bottom": _round(
                            origin_low,
                            8,
                        ),
                        "top": _round(
                            origin_high,
                            8,
                        ),
                        "midpoint": _round(
                            (
                                origin_low
                                + origin_high
                            ) / 2.0,
                            8,
                        ),
                        "created_index": int(index),
                        "created_time": _timestamp(
                            normalized,
                            index,
                        ),
                        "displacement_atr": _round(
                            displacement_body
                            / atr_value,
                            8,
                        ),
                    }
                )

    return {
        "bullish": bullish[-5:],
        "bearish": bearish[-5:],
    }



def relative_volume_snapshot(
    df: Optional[pd.DataFrame],
    *,
    lookback: int = 20,
) -> Dict[str, Any]:
    """Closed-bar participation facts; never an order-book proxy.

    RVOL is normalized by the median of prior closed candles so the feature is
    comparable across regimes.  It intentionally describes participation only;
    it does not label support/resistance strength by itself.
    """

    frame = normalize_ohlcv(df)
    if frame is None or frame.empty or "volume" not in frame.columns:
        return {
            "valid": False,
            "rvol": None,
            "volume": None,
            "median_volume": None,
            "lookback": int(max(lookback, 2)),
        }

    window = max(int(lookback), 2)
    current = _finite(frame.iloc[-1].get("volume"), 0.0)
    history = pd.to_numeric(
        frame.iloc[max(0, len(frame)-window-1):-1]["volume"],
        errors="coerce",
    ).dropna()
    history = history.loc[history > 0]

    if current <= 0 or history.empty:
        return {
            "valid": False,
            "rvol": None,
            "volume": current if current > 0 else None,
            "median_volume": None,
            "lookback": window,
        }

    median_volume = float(history.median())
    if median_volume <= 0:
        return {
            "valid": False,
            "rvol": None,
            "volume": current,
            "median_volume": None,
            "lookback": window,
        }

    row = frame.iloc[-1]
    high = _finite(row.get("high"), 0.0)
    low = _finite(row.get("low"), 0.0)
    open_price = _finite(row.get("open"), 0.0)
    close = _finite(row.get("close"), 0.0)
    candle_range = max(high-low, 1e-12)

    return {
        "valid": True,
        "rvol": _round(current / median_volume, 8),
        "volume": _round(current, 8),
        "median_volume": _round(median_volume, 8),
        "lookback": window,
        "body_ratio": _round(abs(close-open_price)/candle_range, 8),
        "close_location": _round((close-low)/candle_range, 8),
        "lower_wick_ratio": _round((min(open_price, close)-low)/candle_range, 8),
        "upper_wick_ratio": _round((high-max(open_price, close))/candle_range, 8),
    }

def build_timeframe_features(
    df: Optional[pd.DataFrame],
    *,
    config: Optional[SwingFeatureConfig] = None,
) -> Dict[str, Any]:
    """构建单个周期的完整特征。"""

    cfg = config or SwingFeatureConfig()

    snapshot = structure_snapshot(
        df
        if df is not None
        else pd.DataFrame(),
        config=cfg,
    )

    if not snapshot["valid"]:
        return {
            **snapshot,
            "fibonacci": {
                "valid": False,
                "levels": {},
            },
            "liquidity": {
                "buy_side": [],
                "sell_side": [],
            },
            "structural_liquidity_proxy": {
                "buy_side": [],
                "sell_side": [],
            },
            "participation": relative_volume_snapshot(df),
            "fvgs": [],
            "order_blocks": {
                "bullish": [],
                "bearish": [],
            },
        }

    return {
        **snapshot,
        "fibonacci": fibonacci_snapshot(
            df,
            config=cfg,
        ),
        "liquidity": liquidity_pools(
            df,
            config=cfg,
        ),
        # Same factual levels, explicitly named so downstream code does not
        # mistake candle-derived levels for a live order book.
        "structural_liquidity_proxy": liquidity_pools(
            df,
            config=cfg,
        ),
        "participation": relative_volume_snapshot(df),
        "fvgs": unmitigated_fvgs(
            df,
            config=cfg,
        ),
        "order_blocks": order_blocks(
            df,
            config=cfg,
        ),
    }



def crypto_reference_levels(
    h4_df: Optional[pd.DataFrame],
    daily_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Causal 24/7 crypto reference levels from closed candles only.

    Crypto trades continuously, so there is no cash-session open/close anchor.
    The most widely observed clock-based references are UTC prior-day, prior-week,
    prior-month and the completed Monday range.  They are returned as market
    reference facts, not as claims about resting order-book liquidity.
    """

    result: Dict[str, Any] = {
        "as_of": None,
        "previous_day_high": None,
        "previous_day_low": None,
        "previous_week_high": None,
        "previous_week_low": None,
        "previous_month_high": None,
        "previous_month_low": None,
        "monday_high": None,
        "monday_low": None,
        "monday_complete": False,
        "timezone": "UTC",
        "closed_bar_only": True,
    }

    h4 = normalize_ohlcv(h4_df)
    if h4 is None or "datetime" not in h4.columns:
        return result

    # Decision time is the close of the latest available closed H4 candle.
    if "close_time" in h4.columns:
        close_times = pd.to_datetime(
            h4["close_time"], errors="coerce", utc=True
        )
        valid_close_times = close_times.dropna()
        if valid_close_times.empty:
            return result
        as_of = valid_close_times.iloc[-1]
    else:
        # Compatibility fallback for legacy data. The caller is still expected
        # to pass a closed-candle snapshot.
        opens = pd.to_datetime(h4["datetime"], errors="coerce", utc=True)
        valid_opens = opens.dropna()
        if valid_opens.empty:
            return result
        as_of = valid_opens.iloc[-1] + pd.Timedelta(hours=4)

    result["as_of"] = as_of.isoformat()

    open_times = pd.to_datetime(
        h4["datetime"], errors="coerce", utc=True
    )
    valid_mask = open_times.notna()
    h4x = h4.loc[valid_mask].copy()
    h4x["_open_utc"] = open_times.loc[valid_mask]

    day_start = as_of.floor("D")
    previous_day_start = day_start - pd.Timedelta(days=1)
    previous_day = h4x.loc[
        (h4x["_open_utc"] >= previous_day_start)
        & (h4x["_open_utc"] < day_start)
    ]
    if not previous_day.empty:
        result["previous_day_high"] = _round(previous_day["high"].max(), 8)
        result["previous_day_low"] = _round(previous_day["low"].min(), 8)

    current_week_start = day_start - pd.Timedelta(days=int(day_start.weekday()))
    previous_week_start = current_week_start - pd.Timedelta(days=7)
    previous_week = h4x.loc[
        (h4x["_open_utc"] >= previous_week_start)
        & (h4x["_open_utc"] < current_week_start)
    ]
    if not previous_week.empty:
        result["previous_week_high"] = _round(previous_week["high"].max(), 8)
        result["previous_week_low"] = _round(previous_week["low"].min(), 8)

    monday_end = current_week_start + pd.Timedelta(days=1)
    monday = h4x.loc[
        (h4x["_open_utc"] >= current_week_start)
        & (h4x["_open_utc"] < monday_end)
        & (h4x["_open_utc"] < as_of)
    ]
    if not monday.empty:
        result["monday_high"] = _round(monday["high"].max(), 8)
        result["monday_low"] = _round(monday["low"].min(), 8)
    result["monday_complete"] = bool(as_of >= monday_end)

    daily = normalize_ohlcv(daily_df)
    if daily is not None and "datetime" in daily.columns:
        daily_times = pd.to_datetime(
            daily["datetime"], errors="coerce", utc=True
        )
        valid_daily = daily.loc[daily_times.notna()].copy()
        valid_daily["_open_utc"] = daily_times.loc[daily_times.notna()]
        month_start = day_start.replace(day=1)
        previous_month_end = month_start
        previous_month_start = (month_start - pd.Timedelta(days=1)).replace(day=1)
        previous_month = valid_daily.loc[
            (valid_daily["_open_utc"] >= previous_month_start)
            & (valid_daily["_open_utc"] < previous_month_end)
        ]
        if not previous_month.empty:
            result["previous_month_high"] = _round(previous_month["high"].max(), 8)
            result["previous_month_low"] = _round(previous_month["low"].min(), 8)

    return result

def build_swing_features(
    daily_df: Optional[pd.DataFrame],
    h4_df: Optional[pd.DataFrame],
    weekly_df: Optional[pd.DataFrame] = None,
    *,
    config: Optional[SwingFeatureConfig] = None,
) -> Dict[str, Any]:
    """构建 Swing 筛选器使用的 1W、1D、4H 多周期特征。"""

    cfg = config or SwingFeatureConfig()

    daily = normalize_ohlcv(daily_df)
    h4 = normalize_ohlcv(h4_df)
    weekly = normalize_ohlcv(weekly_df)

    if weekly is None:
        weekly = aggregate_weekly(daily)

    return {
        "weekly": build_timeframe_features(
            weekly,
            config=cfg,
        ),
        "daily": build_timeframe_features(
            daily,
            config=cfg,
        ),
        "h4": build_timeframe_features(
            h4,
            config=cfg,
        ),
        "period_levels": previous_period_levels(
            daily
        ),
        "crypto_reference_levels": crypto_reference_levels(
            h4,
            daily,
        ),
        "data_quality": {
            "weekly_bars": (
                int(len(weekly))
                if weekly is not None
                else 0
            ),
            "daily_bars": (
                int(len(daily))
                if daily is not None
                else 0
            ),
            "h4_bars": (
                int(len(h4))
                if h4 is not None
                else 0
            ),
            "no_lookahead": True,
        },
    }


__all__ = [
    "SwingFeatureConfig",
    "aggregate_weekly",
    "atr_series",
    "build_swing_features",
    "build_timeframe_features",
    "classify_market_state",
    "confirmed_swing_points",
    "crypto_reference_levels",
    "efficiency_ratio",
    "ema_series",
    "fibonacci_snapshot",
    "liquidity_pools",
    "normalize_ohlcv",
    "order_blocks",
    "previous_period_levels",
    "relative_volume_snapshot",
    "rsi_series",
    "structure_snapshot",
    "true_range",
    "unmitigated_fvgs",
]


