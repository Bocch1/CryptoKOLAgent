"""Serializable state of a closed-candle cache window."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


MarketType = Literal["SPOT", "PERPETUAL", "OPTION", "CFD"]


class DataWindow(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True, str_strip_whitespace=True)

    symbol: str
    timeframe: str
    market_type: MarketType | None = None
    first_bar_time: str | None = None
    last_closed_bar_time: str | None = None
    updated_at: str | None = None
    bar_count: int = Field(0, ge=0)
    source: str = "LOCAL_CACHE"
    is_stale: bool = False
    stale_reason: str = ""
    error: str = ""
