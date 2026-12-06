"""Opt-in, versioned research-host contract for locally trusted strategy plugins.

This host never authorizes trades. It is NOT an untrusted-code sandbox:
Python factories run in the caller's process. Only enable audited local plugins.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Any

from .contracts import ExtensionManifest, PluginEvaluation, StrategyContext, StrategyProposal
from .contracts_v1_1 import AuditRecord, StrategyInvocation, require_supported_spi
from .registry import ExtensionRegistry

MAX_PROPOSALS_PER_EVALUATION = 128


@dataclass(frozen=True, slots=True)
class ResearchReadiness:
    """Deterministic preflight; one machine-readable reason per rejected request."""

    ready: bool
    reason_code: str


@dataclass(frozen=True, slots=True)
class ResearchObservation:
    """A version-bound, non-executable result with opt-in persistence provenance."""

    invocation: StrategyInvocation
    status: str
    reason_code: str
    proposals: tuple[StrategyProposal, ...] = ()
    audit_record: AuditRecord | None = None

    @property
    def executable(self) -> bool:
        return False


def research_readiness(
    manifest: ExtensionManifest,
    context: StrategyContext,
    invocation: StrategyInvocation,
    *,
    explicitly_allowed: frozenset[str] = frozenset(),
) -> ResearchReadiness:
    """Validate version, context, identity and history without importing plugins.

    A legacy StrategyContext has no exchange venue or verified snapshot digest.
    The calling adapter must construct and verify its SnapshotIdentity first.
    """
    if not isinstance(manifest, ExtensionManifest) or not isinstance(context, StrategyContext):
        raise TypeError("Invalid research preflight arguments")
    if not isinstance(invocation, StrategyInvocation):
        raise TypeError("Invalid strategy invocation")

    # This research host cannot be used as a paper/live execution gateway.
    if invocation.mode not in {"RESEARCH", "SHADOW"}:
        return ResearchReadiness(False, "RESEARCH_MODE_ONLY")
    if manifest.kind != "strategy":
        return ResearchReadiness(False, "NOT_A_STRATEGY")
    try:
        require_supported_spi(manifest.api_version)
    except ValueError:
        return ResearchReadiness(False, "UNSUPPORTED_SPI_VERSION")
    if invocation.extension_id != manifest.extension_id or invocation.extension_version != manifest.version:
        return ResearchReadiness(False, "INVOCATION_MANIFEST_MISMATCH")
    if not manifest.enabled or manifest.extension_id not in explicitly_allowed:
        return ResearchReadiness(False, "PLUGIN_NOT_ALLOWED")
    identity = invocation.snapshot.instrument
    if (identity.symbol != context.instrument_id or
            identity.asset_class != context.asset_class or
            identity.instrument_type != context.instrument_type or
            invocation.snapshot.asof_utc != context.asof_utc):
        return ResearchReadiness(False, "SNAPSHOT_CONTEXT_MISMATCH")
    if not manifest.compatible(context.asset_class, context.instrument_type, context.trading_style):
        return ResearchReadiness(False, "INCOMPATIBLE_INSTRUMENT")
    frame_sizes = {frame.timeframe: len(frame.bars) for frame in context.frames}
    if any(tf not in frame_sizes for tf in manifest.required_timeframes):
        return ResearchReadiness(False, "MISSING_REQUIRED_TIMEFRAME")
    if any(frame_sizes.get(tf, 0) < minimum for tf, minimum in manifest.minimum_closed_bars):
        return ResearchReadiness(False, "INSUFFICIENT_CLOSED_HISTORY")
    return ResearchReadiness(True, "READY")


def _validate_output(result: Any, context: StrategyContext) -> tuple[StrategyProposal, ...]:
    if not isinstance(result, PluginEvaluation):
        raise TypeError("Invalid evaluation output")
    if not isinstance(result.proposals, tuple) or len(result.proposals) > MAX_PROPOSALS_PER_EVALUATION:
        raise ValueError("Invalid proposal count")
    identifiers: set[str] = set()
    for proposal in result.proposals:
        if not isinstance(proposal, StrategyProposal):
            raise TypeError("Invalid proposal type")
        if proposal.proposal_id in identifiers:
            raise ValueError("Duplicate proposal ID")
        identifiers.add(proposal.proposal_id)
        if not isinstance(proposal.evidence_refs, tuple) or not set(proposal.evidence_refs).issubset(context.available_facts):
            raise ValueError("Unknown proposal evidence")
        if proposal.geometry is not None and proposal.geometry.expires_at_utc <= context.asof_utc:
            raise ValueError("Expired proposal geometry")
    return result.proposals


def _audit_record(invocation: StrategyInvocation, status: str, reason: str, count: int) -> AuditRecord:
    digest = sha256((invocation.run_id + "|" + invocation.extension_id + "|" +
                     invocation.snapshot.snapshot_sha256).encode("utf-8")).hexdigest()[:24]
    return AuditRecord.create("research." + digest, invocation, "RESEARCH_EVALUATED",
                              {"status": status, "reason_code": reason, "proposal_count": count,
                               "spi_version": "1.1"})


class VersionedResearchHost:
    """Unifies SPI 1.0 and 1.1 evaluation signatures without modifying legacy hosts.

    The host evaluates only explicitly enabled trusted local extensions and
    returns observation records, never order authorization or execution rights.
    No timeout, memory or process isolation is claimed for in-process plugins.
    """

    def __init__(self, registry: ExtensionRegistry, *, explicitly_allowed: frozenset[str] = frozenset()):
        self.registry = registry
        self.explicitly_allowed = explicitly_allowed

    def evaluate(self, context: StrategyContext, invocation: StrategyInvocation) -> ResearchObservation:
        if not isinstance(context, StrategyContext) or not isinstance(invocation, StrategyInvocation):
            raise TypeError("A typed context and invocation are required")
        try:
            manifest = self.registry.get(invocation.extension_id)
        except KeyError:
            return ResearchObservation(invocation, "REJECTED", "UNKNOWN_EXTENSION",
                                       audit_record=_audit_record(invocation, "REJECTED", "UNKNOWN_EXTENSION", 0))
        readiness = research_readiness(manifest, context, invocation,
                                       explicitly_allowed=self.explicitly_allowed)
        if not readiness.ready:
            observation = ResearchObservation(invocation, "SKIPPED", readiness.reason_code)
            return ResearchObservation(invocation, observation.status, observation.reason_code,
                                       audit_record=_audit_record(invocation, observation.status, observation.reason_code, 0))
        try:
            # No import happens before readiness/allowlist checks.
            plugin = self.registry.instantiate(invocation.extension_id, explicitly_allowed=self.explicitly_allowed)
            method = getattr(plugin, "evaluate", None)
            if not callable(method):
                raise TypeError("Plugin is missing evaluate")
            _, minor = require_supported_spi(manifest.api_version)
            result = method(context) if minor == 0 else method(context, invocation)
            proposals = _validate_output(result, context)
            return ResearchObservation(invocation, "OBSERVED", "EVALUATION_COMPLETED", proposals,
                                       _audit_record(invocation, "OBSERVED", "EVALUATION_COMPLETED", len(proposals)))
        except (KeyError, ValueError, TypeError, PermissionError, ImportError, AttributeError):
            return ResearchObservation(invocation, "REJECTED", "INVALID_PLUGIN_RESULT",
                                       audit_record=_audit_record(invocation, "REJECTED", "INVALID_PLUGIN_RESULT", 0))
        except Exception:
            # Never echo arbitrary plugin errors: they may contain local secrets.
            return ResearchObservation(invocation, "FAILED", "PLUGIN_RUNTIME_ERROR",
                                       audit_record=_audit_record(invocation, "FAILED", "PLUGIN_RUNTIME_ERROR", 0))
