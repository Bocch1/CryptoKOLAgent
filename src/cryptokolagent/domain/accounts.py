"""Account identifiers and portfolio exposure accounting contracts."""
from dataclasses import dataclass

@dataclass(frozen=True)
class AccountIdentity:
    account_id: str
    venue: str
    settlement_currency: str
