"""Point-in-time observation of the BTC Fear & Greed Index."""
from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class FearGreedReading:
    score: int
    classification: str
    observed_at: datetime
    available_at: datetime

    def supports_pullback(self, side: int) -> bool:
        bands = {"Fear", "Extreme Fear"} if side > 0 else {"Greed", "Extreme Greed"}
        return self.classification in bands

    def provenance(self) -> dict:
        return {
            "score": self.score,
            "classification": self.classification,
            "observed_at": self.observed_at.isoformat(),
            "available_at": self.available_at.isoformat(),
            "source": "Alternative.me",
        }
