"""Research-only volume participation confirmation for 1D LOOKBACK FLIP.

This is a causal, explicit optional filter applied at completed DAILY SIGNAL close.
Both the day's volume and the previous N daily volumes are known then.
PURE is not touched; rejected LOOKBACK orders never reserve risk/margin.

Theoretical motivation: a level-role flip with below-normal participation
may represent a low-conviction breakout. Not a proven predictive relationship.
The observed threshold/window have been examined on historical data;
forward paper validation is essential before any live use.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from math import isfinite
from typing import Any
import pandas as pd
from .structure_flip_core import Complementary1DFlipV34, V34Config, Opportunity

VERSION_V35='complementary-1d-flip-v35.0-volume-research'

@dataclass(frozen=True)
class V35Config(V34Config):
    participation_days: int = 5
    minimum_relative_volume: float = 1.0
    lookback_volume_confirmation: bool = True

    def __post_init__(self):
        super().__post_init__()
        if self.participation_days < 2 or self.participation_days > 60:
            raise ValueError('participation_days must be 2..60')
        if self.minimum_relative_volume <= 0 or not isfinite(self.minimum_relative_volume):
            raise ValueError('minimum_relative_volume must be finite and >0')

class Complementary1DFlipV35(Complementary1DFlipV34):
    def __init__(self,config: V35Config | None=None):
        cfg=config or V35Config()
        if not isinstance(cfg,V35Config):
            raise TypeError('V35Config is required')
        super().__init__(cfg)
        self._prior_day_volumes: deque[float] = deque(maxlen=cfg.participation_days)
        self._signal_volume: float | None = None

    def on_daily_closed_bar(self, bar: dict, *, allow_orders: bool=True) -> None:
        volume = float(bar['volume']) if 'volume' in bar else float('nan')
        if not isfinite(volume) or volume < 0:
            raise ValueError('daily trading volume must be finite and nonnegative')
        # The current (already CLOSED) daily bar is available as signal evidence.
        # Historical comparison excludes today's volume to prevent a moving
        # denominator from hiding weak participation.
        self._signal_volume=volume
        try:
            super().on_daily_closed_bar(bar, allow_orders=allow_orders)
        finally:
            self._prior_day_volumes.append(volume)
            self._signal_volume=None

    def _allow_new_candidate(self,o: Opportunity,at: pd.Timestamp) -> bool:
        c=self.config
        if o.algorithm!='LOOKBACK' or not c.lookback_volume_confirmation:
            return True
        if len(self._prior_day_volumes)<c.participation_days:
            self._audit('REJECT',at,o.opportunity_id,reason='V35_VOLUME_NOT_READY',source=o.algorithm)
            return False
        average=sum(self._prior_day_volumes)/c.participation_days
        if average<=0:
            self._audit('REJECT',at,o.opportunity_id,reason='V35_VOLUME_INVALID_BASELINE',source=o.algorithm)
            return False
        relative=self._signal_volume/average
        if relative + 1e-12 < c.minimum_relative_volume:
            self._audit('REJECT',at,o.opportunity_id,reason='V35_LOW_PARTICIPATION',
                        source=o.algorithm,relative_volume=round(relative,6),
                        volume=float(self._signal_volume),previous_average=round(average,6))
            return False
        return True

    def report(self)->dict:
        r=super().report()
        r['version']=VERSION_V35
        r['volume_filter_description']='LOOKBACK FLIP daily completed volume vs mean of previous complete daily bars; PURE unchanged'
        return r
