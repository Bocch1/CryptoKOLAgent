"""Fixed-initial-account-R, three-tranche exits for Swing native S/R limits.

R in account USD is 3% of *initial* equity; exit prices use the original
entry-to-structural-wick-stop distance (price R). Fractions apply to initial
filled quantity and sum to 100%. Realized PnL includes execution costs.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class NativePassiveExitPolicy:
    tp1_r: float = 1.0
    tp1_fraction: float = 0.20
    tp2_r: float = 2.0
    tp2_fraction: float = 0.40
    tp3_r: float = 3.0
    # After TP1 keep a little initial-price-risk below entry (LONG), or above (SHORT).
    protected_stop_offset_r: float = 0.10
    # After TP2 protect the remaining 40% at +0.9R, just before TP1.
    tp2_protected_stop_r: float = 0.90

    @property
    def tp3_fraction(self) -> float:
        return 1.0 - self.tp1_fraction - self.tp2_fraction

    def __post_init__(self) -> None:
        values = (self.tp1_r, self.tp2_r, self.tp3_r,
                  self.tp1_fraction, self.tp2_fraction,
                  self.protected_stop_offset_r, self.tp2_protected_stop_r)
        if not all(math.isfinite(float(x)) for x in values):
            raise ValueError('INVALID_NATIVE_PARTIAL_TAKE_PROFIT')
        if not (0 < self.tp1_r < self.tp2_r < self.tp3_r and
                0 < self.tp1_fraction < 1 and 0 < self.tp2_fraction < 1 and
                self.tp3_fraction > 1e-9):
            raise ValueError('INVALID_NATIVE_PARTIAL_TAKE_PROFIT')
        if not (0 <= self.protected_stop_offset_r < 1 and
                0 <= self.tp2_protected_stop_r < self.tp1_r):
            raise ValueError('INVALID_NATIVE_PROTECTED_STOP')
