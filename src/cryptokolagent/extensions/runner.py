"""Research-only strategy host with isolated errors and strict proposal validation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .contracts import StrategyContext, PluginEvaluation, StrategyProposal
from .registry import ExtensionRegistry


@dataclass(frozen=True, slots=True)
class ExtensionRun:
    extension_id: str
    status: str
    proposals: tuple[StrategyProposal, ...] = ()
    reason_code: str = ""

    @property
    def executable(self) -> bool:
        return False


class ResearchHost:
    """Evaluate independently without connecting plugins to recommendation authority."""

    def __init__(self, registry: ExtensionRegistry, *, explicitly_allowed: frozenset[str] = frozenset()):
        self.registry = registry
        self.explicitly_allowed = explicitly_allowed

    def evaluate(self, context: StrategyContext, extension_ids: tuple[str, ...]) -> tuple[ExtensionRun, ...]:
        if len(extension_ids) != len(set(extension_ids)):
            raise ValueError("Duplicate requested extension ID")
        outcomes = []
        for extension_id in extension_ids:
            try:
                manifest = self.registry.get(extension_id)
                if manifest.kind != "strategy":
                    raise ValueError("Extension does not implement a strategy")
                if not manifest.compatible(context.asset_class, context.instrument_type, context.trading_style):
                    outcomes.append(ExtensionRun(extension_id, "SKIPPED", reason_code="INCOMPATIBLE_INSTRUMENT"))
                    continue
                if any(timeframe not in {frame.timeframe for frame in context.frames}
                       for timeframe in manifest.required_timeframes):
                    outcomes.append(ExtensionRun(extension_id, "SKIPPED", reason_code="MISSING_REQUIRED_TIMEFRAME"))
                    continue
                frame_sizes = {frame.timeframe: len(frame.bars) for frame in context.frames}
                if any(frame_sizes.get(tf, 0) < count for tf, count in manifest.minimum_closed_bars):
                    outcomes.append(ExtensionRun(extension_id, "SKIPPED", reason_code="INSUFFICIENT_CLOSED_HISTORY"))
                    continue
                plugin = self.registry.instantiate(extension_id, explicitly_allowed=self.explicitly_allowed)
                evaluate = getattr(plugin, "evaluate", None)
                if not callable(evaluate):
                    raise TypeError("Strategy plugin has no evaluate(context) method")
                result = evaluate(context)
                if not isinstance(result, PluginEvaluation):
                    raise TypeError("Strategy plugin returned an invalid output contract")
                for proposal in result.proposals:
                    if not isinstance(proposal, StrategyProposal):
                        raise TypeError("Invalid strategy proposal")
                    if not set(proposal.evidence_refs).issubset(context.available_facts):
                        raise ValueError("Plugin referenced evidence outside its context")
                    if proposal.geometry and proposal.geometry.expires_at_utc <= context.asof_utc:
                        raise ValueError("Proposal has already expired")
                outcomes.append(ExtensionRun(extension_id, "OBSERVED", result.proposals))
            except (KeyError, ValueError, TypeError, PermissionError, ImportError, AttributeError) as exc:
                outcomes.append(ExtensionRun(extension_id, "REJECTED", reason_code=type(exc).__name__.upper()))
            except Exception:
                outcomes.append(ExtensionRun(extension_id, "FAILED", reason_code="PLUGIN_ERROR"))
        return tuple(outcomes)
