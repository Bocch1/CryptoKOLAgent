import pandas as pd
import numpy as np

class MomentumAnalyzer:
    @staticmethod
    def calculate_atr(df: pd.DataFrame, period: int = 14) -> float:
        high = df["high"]
        low = df["low"]
        close = df["close"].shift(1)
        tr = np.maximum(high - low, np.maximum(np.abs(high - close), np.abs(low - close)))
        atr = tr.rolling(period).mean().iloc[-1]
        return round(float(atr), 2)

    @staticmethod
    def calculate_rsi(df: pd.DataFrame, period: int = 14) -> float:
        delta = df["close"].diff()
        gain = (delta.where(delta > 0, 0)).rolling(period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
        rs = gain / (loss + 1e-9)
        rsi = 100 - (100 / (1 + rs))
        return round(float(rsi.iloc[-1]), 2)
