"""Order identity and side-independent portfolio ownership."""
from dataclasses import dataclass

@dataclass(frozen=True)
class OrderIdentity:
    client_order_id: str
    strategy_instance_id: str
    instrument_id: str
    account_id: str
