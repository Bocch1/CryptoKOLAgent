"""Read-only observability for Swing RecommendationEngine runs.

This module records timing and candidate conversion facts. It must not alter
recommendation state, candidate lifecycle, trade geometry, risk, or execution.
It instruments already-created engine components by introspection; it never
calls Screener/Scorer/Planner directly.
"""
from __future__ import annotations

import math
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Mapping, Optional

OBSERVABILITY_VERSION = "swing-observability-2026-10-v23.31-ready-semantics"


def _finite(value: Any) -> Optional[float]:
    try:
        x=float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return x if math.isfinite(x) else None


def _dump(value: Any) -> Any:
    if value is None or isinstance(value,(str,int,float,bool)):
        return value
    if isinstance(value, Mapping):
        return {str(k):_dump(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,set)):
        return [_dump(v) for v in value]
    fn=getattr(value,"model_dump",None)
    if callable(fn):
        try: return _dump(fn())
        except Exception: pass
    raw=getattr(value,"__dict__",None)
    if isinstance(raw,dict):
        return {str(k):_dump(v) for k,v in raw.items() if not str(k).startswith("_")}
    return str(value)


def _percentile(values:list[float], q:float)->Optional[float]:
    if not values: return None
    xs=sorted(values)
    if len(xs)==1: return xs[0]
    pos=(len(xs)-1)*q; lo=int(math.floor(pos)); hi=int(math.ceil(pos))
    if lo==hi: return xs[lo]
    w=pos-lo
    return xs[lo]*(1-w)+xs[hi]*w


def _reason_list(value:Any)->list[str]:
    payload=_dump(value)
    if not isinstance(payload,Mapping): return []
    raw=payload.get("reason_codes") or []
    if not isinstance(raw,list): raw=[raw]
    out=[]
    for x in raw:
        s=str(x or "").strip().upper()
        if s and s not in out: out.append(s)
    return out


@dataclass
class _Timing:
    values:list[float]=field(default_factory=list)
    def add(self,x:float)->None:
        v=_finite(x)
        if v is not None and v>=0: self.values.append(v)
    def summary(self)->Dict[str,Any]:
        if not self.values:
            return {"count":0,"total_seconds":0.0,"mean_ms":None,"p50_ms":None,"p95_ms":None,"max_ms":None}
        return {
            "count":len(self.values),
            "total_seconds":round(sum(self.values),6),
            "mean_ms":round(statistics.fmean(self.values)*1000,4),
            "p50_ms":round((_percentile(self.values,.5) or 0)*1000,4),
            "p95_ms":round((_percentile(self.values,.95) or 0)*1000,4),
            "max_ms":round(max(self.values)*1000,4),
        }


@dataclass
class _Facts:
    candidate_id:str
    playbook:Optional[str]=None
    direction:Optional[str]=None
    stages:set[str]=field(default_factory=set)
    states:Counter=field(default_factory=Counter)
    reasons:set[str]=field(default_factory=set)
    evidence:list[float]=field(default_factory=list)
    net_rr:list[float]=field(default_factory=list)
    gross_rr:list[float]=field(default_factory=list)
    entry_sources:Counter=field(default_factory=Counter)
    target_sources:Counter=field(default_factory=Counter)
    entry_rejections:Counter=field(default_factory=Counter)
    nearest_target_net_rr:list[float]=field(default_factory=list)
    best_market_target_net_rr:list[float]=field(default_factory=list)
    best_market_target_gross_rr:list[float]=field(default_factory=list)
    best_market_target_rank:list[int]=field(default_factory=list)
    first_target_rank_meeting_minimum:list[int]=field(default_factory=list)
    minimum_net_rr:list[float]=field(default_factory=list)
    later_target_can_meet_minimum:bool=False
    tp1_net_rr:list[float]=field(default_factory=list)
    tp2_net_rr:list[float]=field(default_factory=list)
    tp1_space_pass:bool=False
    target_ladder_pass:bool=False
    farther_target_meets_minimum:bool=False
    qualified_target_count:list[int]=field(default_factory=list)
    strong_obstacle_count:list[int]=field(default_factory=list)
    weak_obstacle_count:list[int]=field(default_factory=list)
    tactical_target_count:list[int]=field(default_factory=list)
    checkpoint_below_1r_count:list[int]=field(default_factory=list)
    projection_target_count:list[int]=field(default_factory=list)
    price_discovery_eligible:bool=False
    projection_used_in_ladder:bool=False
    tp1_zone_families:Counter=field(default_factory=Counter)
    blocking_obstacle_below_1r:bool=False
    management_target_zone_score:list[float]=field(default_factory=list)
    management_target_net_rr:list[float]=field(default_factory=list)
    management_target_rank:list[int]=field(default_factory=list)
    skipped_near_obstacle_count:list[int]=field(default_factory=list)
    management_target_available:bool=False
    strategic_target_net_rr:list[float]=field(default_factory=list)
    strategic_target_rank:list[int]=field(default_factory=list)
    strategic_target_available:bool=False
    entry_policies:Counter=field(default_factory=Counter)
    sr_touch_seen:bool=False
    sr_confirmation_seen:bool=False
    sr_confirmation_types:Counter=field(default_factory=Counter)
    planner_build_count:int=0
    setup_ready:bool=False
    price_confirmed:bool=False
    passive_ready:bool=False
    momentum_detected:bool=False
    evidence_ok:bool=False
    planner_seen:bool=False
    entry_reference:bool=False
    entry_executable:bool=False
    stop_valid:bool=False
    target_available:bool=False
    rr_pass:bool=False
    risk_pass:bool=False
    plan_feasible:bool=False
    actionable:bool=False
    prior_sweep_context:bool=False
    mss_context_seen:bool=False
    mss_context_qualified:bool=False
    mss_context_path:str=""
    mss_htf_location:bool=False
    mss_daily_conflict:bool=False
    mss_impulse_ok:bool=False
    mss_reclaim_ok:bool=False
    mss_rejection_reasons:Counter=field(default_factory=Counter)
    mss_impulse_scores:list[float]=field(default_factory=list)
    mss_displacements:list[float]=field(default_factory=list)
    confluence_scores:list[float]=field(default_factory=list)
    confluence_sources:Counter=field(default_factory=Counter)
    policy_rr_pass:set[str]=field(default_factory=set)
    policy_plan_feasible:set[str]=field(default_factory=set)
    actionable_policies:set[str]=field(default_factory=set)
    # Policy-specific planner snapshots.  Keep these separate from candidate
    # lifecycle reason codes so positive screener states (e.g.
    # MOMENTUM_ENTRY_READY) can never be mislabeled as planner rejections.
    policy_rejection_reasons:dict[str,set[str]]=field(default_factory=dict)
    policy_tp1_net_rr:dict[str,list[float]]=field(default_factory=dict)
    policy_nearest_target_net_rr:dict[str,list[float]]=field(default_factory=dict)
    policy_best_market_target_net_rr:dict[str,list[float]]=field(default_factory=dict)
    policy_strategic_target_net_rr:dict[str,list[float]]=field(default_factory=dict)
    policy_blocking_obstacle_below_1r:set[str]=field(default_factory=set)
    policy_tp1_space_pass:set[str]=field(default_factory=set)
    policy_strategic_target_available:set[str]=field(default_factory=set)
    regime_seen:bool=False
    regime_confirmation_qualified:bool=False
    regime_passive_qualified:bool=False
    regime_path:str=""
    regime_daily_direction:str=""
    regime_daily_regime:str=""
    regime_h4_direction:str=""
    regime_h4_regime:str=""
    regime_daily_trend_aligned:bool=False
    regime_daily_trend_conflict:bool=False
    regime_h4_trend_aligned:bool=False
    regime_rejection_reasons:Counter=field(default_factory=Counter)
    # v19.2: regime lifecycle and decision-time paths must not be conflated.
    regime_current_path:str=""
    regime_current_confirmation_qualified:bool=False
    regime_current_passive_qualified:bool=False
    regime_current_h4_trend_aligned:bool=False
    regime_current_daily_trend_aligned:bool=False
    regime_current_daily_trend_conflict:bool=False
    regime_seen_paths:set[str]=field(default_factory=set)
    regime_confirmation_qualified_paths:set[str]=field(default_factory=set)
    regime_passive_qualified_paths:set[str]=field(default_factory=set)
    regime_ready_paths:set[str]=field(default_factory=set)
    regime_rr_pass_paths:set[str]=field(default_factory=set)
    regime_plan_feasible_paths:set[str]=field(default_factory=set)
    regime_actionable_paths:set[str]=field(default_factory=set)

    def blocker(self)->str:
        if self.actionable: return "ACTIONABLE"
        if not self.setup_ready:
            return "SETUP_NOT_READY"
        if not self.evidence_ok: return "INSUFFICIENT_EVIDENCE"
        if not self.planner_seen: return "PLANNER_NOT_REACHED"
        # Preserve explicit planner-policy failures instead of allowing them to
        # fall through and masquerade as target/geometry blockers.
        for reason in (
            "UNSUPPORTED_ENTRY_POLICY",
            "MOMENTUM_ENTRY_NOT_READY",
            "MOMENTUM_SETUP_NOT_CLOSED_BAR_CAUSAL",
            "MOMENTUM_EXECUTION_NOT_SUPPORTED",
            "MOMENTUM_EXECUTION_CONTRACT_INVALID",
        ):
            if reason in self.reasons:
                return reason
        if not self.entry_reference: return "MISSING_ENTRY_REFERENCE"
        if not self.entry_executable: return "NO_PASSIVE_ENTRY_REFERENCE"
        if not self.stop_valid: return "INVALID_STOP_GEOMETRY"
        if not self.target_available:
            if "NO_QUALIFIED_TARGET" in self.reasons: return "NO_QUALIFIED_TARGET"
            return "NO_VALID_TARGET"
        if not self.rr_pass:
            if "STRONG_NEAR_OBSTACLE_BELOW_1R" in self.reasons: return "STRONG_NEAR_OBSTACLE_BELOW_1R"
            if "INSUFFICIENT_TP1_SPACE" in self.reasons: return "INSUFFICIENT_TP1_SPACE"
            if "STRATEGIC_TARGET_TOO_FAR" in self.reasons: return "STRATEGIC_TARGET_TOO_FAR"
            if "INSUFFICIENT_TP2_SPACE" in self.reasons: return "INSUFFICIENT_TP2_SPACE"
            return "INSUFFICIENT_TARGET_SPACE"
        if not self.risk_pass: return "RISK_BLOCKED"
        if not self.plan_feasible: return "OTHER_PLAN_FEASIBILITY_BLOCK"
        return "PLAN_FEASIBLE_NOT_ACTIONABLE"


class CandidateFunnelRegistry:
    def __init__(self, *, evidence_threshold:Optional[float]=None)->None:
        self.evidence_threshold=_finite(evidence_threshold)
        self._facts:dict[str,_Facts]={}
        self._timings:dict[str,_Timing]=defaultdict(_Timing)
        self._wrapped_ids:set[tuple[int,str]]=set()

    def add_timing(self,name:str,seconds:float)->None:
        self._timings[str(name)].add(seconds)

    def _get(self,cid:str)->_Facts:
        return self._facts.setdefault(cid,_Facts(cid))

    @staticmethod
    def _observe_candidate_context(f:_Facts, c:Mapping[str,Any])->None:
        family=str(c.get("playbook") or f.playbook or "").upper().strip()
        if family and family != "SR_INTERACTION":
            raise RuntimeError(
                f"Legacy Swing playbook is not supported by v23.13: {family}"
            )
        if family:
            f.playbook="SR_INTERACTION"

        events=c.get("events") if isinstance(c.get("events"),list) else []
        base=next((
            e for e in events
            if isinstance(e,Mapping)
            and isinstance(e.get("details"),Mapping)
            and bool(e.get("details",{}).get("candidate_trigger"))
        ), None)
        if base is None:
            base=next((
                e for e in events
                if isinstance(e,Mapping)
                and str(e.get("event_type") or "").upper() not in {
                    "LIQUIDITY_SWEEP", "SR_TOUCH", "SR_CONFIRMATION", "SR_INVALIDATION"
                }
            ), None)

        for event in events:
            if not isinstance(event,Mapping):
                continue
            event_type=str(event.get("event_type") or "").upper()
            if event_type=="LIQUIDITY_SWEEP":
                f.prior_sweep_context=True
            elif event_type=="SR_TOUCH":
                f.sr_touch_seen=True
            elif event_type=="SR_CONFIRMATION":
                f.sr_confirmation_seen=True
                details=event.get("details") if isinstance(event.get("details"),Mapping) else {}
                kind=str(details.get("interaction_type") or "UNKNOWN").upper().strip()
                if kind:
                    f.sr_confirmation_types[kind]=1

        details=base.get("details") if isinstance(base,Mapping) and isinstance(base.get("details"),Mapping) else {}
        setup=details.get("setup_facts") if isinstance(details.get("setup_facts"),Mapping) else {}
        if str(setup.get("entry_policy") or "").upper()=="PASSIVE_LIMIT":
            f.passive_ready=True
            score=_finite(setup.get("confluence_score"))
            if score is not None:
                f.confluence_scores.append(score)
            for source in (setup.get("confluence_sources") or []):
                name=str(source or "").strip().upper()
                if name:
                    f.confluence_sources[name]=1

    def observe_recommendation(self,result:Any)->None:
        p=_dump(result)
        if not isinstance(p,Mapping): return
        c=p.get("candidate") if isinstance(p.get("candidate"),Mapping) else {}
        cid=str(c.get("candidate_id") or "").strip()
        if not cid: return
        f=self._get(cid)
        self._observe_candidate_context(f,c)
        f.playbook=str(c.get("playbook") or f.playbook or "") or None
        f.direction=str(c.get("direction") or f.direction or "") or None
        stage=str(c.get("stage") or "").upper()
        if stage: f.stages.add(stage)
        if stage=="CONFIRMED": f.setup_ready=True
        state=str(p.get("state") or "").upper()
        if state: f.states[state]+=1
        reasons=_reason_list(p); f.reasons.update(reasons)
        if "SETUP_READY" in reasons or "CANDIDATE_CONFIRMED" in reasons:
            f.setup_ready=True
        if "PRICE_ACTION_CONFIRMED" in reasons:
            # Price-action confirmation is observational only in the active
            # v23.16+ S/R lifecycle.  The screener keeps such candidates in
            # DEVELOPING / WAITING_SR_HOLD_AFTER_CONFIRMATION until the
            # pre-touch passive contract is actually ready.  Do not promote
            # this fact to setup_ready in diagnostics.
            f.price_confirmed=True
        if "PASSIVE_LIMIT_READY" in reasons:
            f.passive_ready=True; f.setup_ready=True
        if "MOMENTUM_SETUP_DETECTED" in reasons:
            f.momentum_detected=True
        snapshot_ready=bool(
            stage=="CONFIRMED"
            or bool({"SETUP_READY","CANDIDATE_CONFIRMED","PASSIVE_LIMIT_READY"} & set(reasons))
        )
        if snapshot_ready and f.regime_current_path:
            f.regime_ready_paths.add(f.regime_current_path)
        ev=c.get("evidence") if isinstance(c.get("evidence"),Mapping) else {}
        score=_finite(ev.get("total_score"))
        if score is not None:
            f.evidence.append(score)
            if f.setup_ready and self.evidence_threshold is not None and score>=self.evidence_threshold:
                f.evidence_ok=True
        if "EVIDENCE_SUFFICIENT" in reasons: f.evidence_ok=True
        if "PLAN_FEASIBLE" in reasons: f.plan_feasible=True
        if state=="ACTIONABLE":
            f.actionable=f.setup_ready=f.evidence_ok=f.entry_reference=f.entry_executable=True
            f.stop_valid=f.target_available=f.rr_pass=f.risk_pass=f.plan_feasible=True
            # Record the entry policy of THIS actionable snapshot.  Do not infer
            # "actionable as passive" merely because the candidate was passive-ready
            # at some earlier point in its lifecycle.
            plan_payload=p.get("plan") if isinstance(p.get("plan"),Mapping) else {}
            action_payload=plan_payload.get("plan") if isinstance(plan_payload.get("plan"),Mapping) else {}
            entry_mode=str(action_payload.get("entry_mode") or "").upper().strip()
            actionable_policy=""
            if entry_mode in {"PASSIVE_LIMIT", "SR_PASSIVE_LIMIT"}:
                actionable_policy="PASSIVE_LIMIT"
            elif entry_mode=="SR_CONFIRMED_RETEST_LIMIT":
                actionable_policy="CONFIRMED_RETEST_LIMIT"
            elif entry_mode=="MOMENTUM_BREAKOUT":
                actionable_policy="MOMENTUM"
            elif entry_mode:
                actionable_policy="CONFIRMATION"
            if actionable_policy:
                f.actionable_policies.add(actionable_policy)
            if f.regime_current_path:
                f.regime_actionable_paths.add(f.regime_current_path)

    def observe_evidence(self,candidate:Any,evidence:Any)->None:
        c=_dump(candidate); e=_dump(evidence)
        if not isinstance(c,Mapping): return
        cid=str(c.get("candidate_id") or "").strip()
        if not cid: return
        f=self._get(cid)
        self._observe_candidate_context(f,c)
        score=_finite(e.get("total_score") if isinstance(e,Mapping) else None)
        if score is not None:
            f.evidence.append(score)
            reasons={str(x).upper() for x in (c.get("reason_codes") or [])}
            if "PRICE_ACTION_CONFIRMED" in reasons:
                f.price_confirmed=True
            ready=(str(c.get("stage") or "").upper()=="CONFIRMED" or "SETUP_READY" in reasons or "PASSIVE_LIMIT_READY" in reasons)
            if ready:
                f.setup_ready=True
            if ready and self.evidence_threshold is not None and score>=self.evidence_threshold:
                f.evidence_ok=True

    def observe_plan_build(self,candidate:Any,build_result:Any)->None:
        c=_dump(candidate); b=_dump(build_result)
        if not isinstance(c,Mapping) or not isinstance(b,Mapping): return
        cid=str(c.get("candidate_id") or b.get("candidate_id") or "").strip()
        if not cid: return
        f=self._get(cid); f.planner_seen=True; f.planner_build_count+=1
        self._observe_candidate_context(f,c)
        f.playbook=str(c.get("playbook") or f.playbook or "") or None
        f.direction=str(c.get("direction") or f.direction or "") or None
        stage=str(c.get("stage") or "").upper()
        if stage: f.stages.add(stage)
        if stage=="CONFIRMED": f.setup_ready=True
        candidate_reasons={str(x).upper().strip() for x in (c.get("reason_codes") or []) if str(x).strip()}
        if {"SETUP_READY","PASSIVE_LIMIT_READY"} & candidate_reasons:
            f.setup_ready=True
        if "PRICE_ACTION_CONFIRMED" in candidate_reasons: f.price_confirmed=True
        if "PASSIVE_LIMIT_READY" in candidate_reasons: f.passive_ready=True
        if "MOMENTUM_SETUP_DETECTED" in candidate_reasons: f.momentum_detected=True
        snapshot_ready=bool(
            stage=="CONFIRMED"
            or bool({"SETUP_READY","PASSIVE_LIMIT_READY"} & candidate_reasons)
        )
        if snapshot_ready and f.regime_current_path:
            f.regime_ready_paths.add(f.regime_current_path)
        reasons=[str(x).upper().strip() for x in (b.get("reason_codes") or []) if str(x).strip()]
        f.reasons.update(reasons)
        d=b.get("diagnostics") if isinstance(b.get("diagnostics"),Mapping) else {}
        plan=b.get("plan") if isinstance(b.get("plan"),Mapping) else None
        entry_policy=str(d.get("entry_policy") or "").upper().strip()
        if not entry_policy and isinstance(plan,Mapping):
            action_payload=plan.get("plan") if isinstance(plan.get("plan"),Mapping) else {}
            entry_mode=str(action_payload.get("entry_mode") or "").upper().strip()
            if entry_mode in {"PASSIVE_LIMIT", "SR_PASSIVE_LIMIT"}: entry_policy="PASSIVE_LIMIT"
            elif entry_mode=="SR_CONFIRMED_RETEST_LIMIT": entry_policy="CONFIRMED_RETEST_LIMIT"
            elif entry_mode=="MOMENTUM_BREAKOUT": entry_policy="MOMENTUM"
            elif entry_mode: entry_policy="CONFIRMATION"
        if entry_policy:
            f.entry_policies[entry_policy]+=1
            if reasons:
                bucket=f.policy_rejection_reasons.setdefault(entry_policy,set())
                bucket.update(reasons)
        missing="MISSING_STANDARDIZED_CONFIRMATION_REFERENCE" in reasons
        no_passive="NO_PASSIVE_ENTRY_REFERENCE" in reasons
        invalid_entry=any(x in reasons for x in {"INVALID_ENTRY_GEOMETRY","INVALID_ENTRY_ZONE","INVALID_ENTRY_ZONE_WIDTH"})
        invalid_stop=any(x in reasons for x in {"MISSING_STRUCTURAL_INVALIDATION","INVALID_LONG_STOP","INVALID_LONG_STOP_DIRECTION","INVALID_SHORT_STOP_DIRECTION","INVALID_STOP_GEOMETRY","ZERO_STOP_DISTANCE"})
        no_target=any(x in reasons for x in {"NO_VALID_TARGET","NO_QUALIFIED_TARGET","INVALID_TARGET_GEOMETRY"})
        risk_blocked=any(x=="RISK_BLOCKED" or x.startswith("RISK_BLOCKED:") or x=="ZERO_POSITION_SIZE" for x in reasons)
        if not missing: f.entry_reference=True
        if f.entry_reference and not no_passive and not invalid_entry: f.entry_executable=True
        stop=_finite(d.get("stop"));
        if f.entry_executable and not invalid_stop and (stop is None or stop>0): f.stop_valid=True
        target=_finite(d.get("target_1"))
        if f.stop_valid and not no_target and (target is not None or "INSUFFICIENT_TARGET_SPACE" in reasons or plan is not None): f.target_available=True
        net=_finite(d.get("net_rr")); gross=_finite(d.get("gross_rr")); min_rr=_finite(d.get("minimum_net_rr"))
        if min_rr is not None: f.minimum_net_rr.append(min_rr)
        if net is not None: f.net_rr.append(net)
        if gross is not None: f.gross_rr.append(gross)

        tp1_net=_finite(d.get("tp1_net_rr"))
        if tp1_net is not None:
            f.tp1_net_rr.append(tp1_net)
            if entry_policy:
                f.policy_tp1_net_rr.setdefault(entry_policy,[]).append(tp1_net)
        tp2_net=_finite(d.get("tp2_net_rr"))
        if tp2_net is not None:
            f.tp2_net_rr.append(tp2_net)
        if bool(d.get("tp1_space_pass")):
            f.tp1_space_pass=True
            if entry_policy:
                f.policy_tp1_space_pass.add(entry_policy)
        if bool(d.get("target_ladder_pass")):
            f.target_ladder_pass=True
            f.rr_pass=True
        if bool(d.get("farther_target_meets_minimum")):
            f.farther_target_meets_minimum=True

        for key, bucket in (
            ("qualified_target_count", f.qualified_target_count),
            ("strong_obstacle_count", f.strong_obstacle_count),
            ("weak_obstacle_count", f.weak_obstacle_count),
            ("tactical_target_count", f.tactical_target_count),
            ("checkpoint_below_1r_count", f.checkpoint_below_1r_count),
            ("projection_target_count", f.projection_target_count),
        ):
            raw_count=d.get(key)
            try:
                if raw_count is not None:
                    bucket.append(int(raw_count))
            except (TypeError,ValueError,OverflowError):
                pass
        if bool(d.get("price_discovery_eligible")):
            f.price_discovery_eligible=True
        if bool(d.get("projection_used_in_ladder")):
            f.projection_used_in_ladder=True
        raw_families=d.get("tp1_zone_families")
        if isinstance(raw_families,list):
            for family in raw_families:
                name=str(family or "").strip().upper()
                if name:
                    f.tp1_zone_families[name]+=1
        if bool(d.get("blocking_obstacle_below_1r")):
            f.blocking_obstacle_below_1r=True
            if entry_policy:
                f.policy_blocking_obstacle_below_1r.add(entry_policy)
        zone_score=_finite(d.get("management_target_zone_score"))
        if zone_score is not None:
            f.management_target_zone_score.append(zone_score)

        # Backward compatibility for older planners only. v14 explicitly
        # publishes target_ladder_pass and must not be upgraded by net_rr alone.
        if "target_ladder_pass" not in d:
            if f.target_available and net is not None and min_rr is not None and net>=min_rr:
                f.rr_pass=True
            elif f.target_available and "INSUFFICIENT_TARGET_SPACE" not in reasons and (plan is not None or risk_blocked):
                f.rr_pass=True

        if f.rr_pass and not risk_blocked and plan is not None: f.risk_pass=True
        current_plan_feasible=bool(plan is not None and not reasons)
        if current_plan_feasible: f.plan_feasible=True
        if "PLAN_FEASIBLE" in reasons: f.plan_feasible=True
        current_rr_for_path=bool(d.get("target_ladder_pass"))
        if "target_ladder_pass" not in d:
            current_rr_for_path=bool(
                f.target_available
                and net is not None
                and min_rr is not None
                and net>=min_rr
            )
        if f.regime_current_path:
            if current_rr_for_path:
                f.regime_rr_pass_paths.add(f.regime_current_path)
            if current_plan_feasible:
                f.regime_plan_feasible_paths.add(f.regime_current_path)
        if entry_policy:
            current_rr_pass=bool(d.get("target_ladder_pass"))
            if "target_ladder_pass" not in d:
                current_rr_pass=bool(
                    f.target_available
                    and net is not None
                    and min_rr is not None
                    and net>=min_rr
                )
            if current_rr_pass:
                f.policy_rr_pass.add(entry_policy)
            if current_plan_feasible:
                f.policy_plan_feasible.add(entry_policy)
        src=d.get("entry_source")
        if src: f.entry_sources[str(src)]+=1
        ts=d.get("target_source")
        if isinstance(ts,list):
            for x in ts:
                if x: f.target_sources[str(x)]+=1
        elif ts: f.target_sources[str(ts)]+=1
        nearest_target_net_rr=_finite(d.get("nearest_target_net_rr"))
        if nearest_target_net_rr is not None:
            f.nearest_target_net_rr.append(nearest_target_net_rr)
            if entry_policy:
                f.policy_nearest_target_net_rr.setdefault(entry_policy,[]).append(nearest_target_net_rr)

        best_market_target_net_rr=_finite(d.get("best_market_target_net_rr"))
        if best_market_target_net_rr is not None:
            f.best_market_target_net_rr.append(best_market_target_net_rr)
            if entry_policy:
                f.policy_best_market_target_net_rr.setdefault(entry_policy,[]).append(best_market_target_net_rr)

        best_market_target_gross_rr=_finite(d.get("best_market_target_gross_rr"))
        if best_market_target_gross_rr is not None:
            f.best_market_target_gross_rr.append(best_market_target_gross_rr)

        best_market_target_rank=d.get("best_market_target_rank")
        try:
            if best_market_target_rank is not None:
                f.best_market_target_rank.append(int(best_market_target_rank))
        except (TypeError,ValueError,OverflowError):
            pass

        first_target_rank=d.get("first_target_rank_meeting_minimum")
        try:
            if first_target_rank is not None:
                f.first_target_rank_meeting_minimum.append(int(first_target_rank))
        except (TypeError,ValueError,OverflowError):
            pass

        if bool(d.get("later_target_can_meet_minimum")):
            f.later_target_can_meet_minimum=True

        management_target_net_rr=_finite(d.get("management_target_net_rr"))
        if management_target_net_rr is not None:
            f.management_target_net_rr.append(management_target_net_rr)

        management_target_rank=d.get("management_target_rank")
        try:
            if management_target_rank is not None:
                f.management_target_rank.append(int(management_target_rank))
        except (TypeError,ValueError,OverflowError):
            pass

        skipped_near=d.get("skipped_near_obstacle_count")
        try:
            if skipped_near is not None:
                f.skipped_near_obstacle_count.append(int(skipped_near))
        except (TypeError,ValueError,OverflowError):
            pass

        if bool(d.get("management_target_available")):
            f.management_target_available=True

        strategic_target_net_rr=_finite(d.get("strategic_target_net_rr"))
        if strategic_target_net_rr is not None:
            f.strategic_target_net_rr.append(strategic_target_net_rr)
            f.strategic_target_available=True
            if entry_policy:
                f.policy_strategic_target_net_rr.setdefault(entry_policy,[]).append(strategic_target_net_rr)
                f.policy_strategic_target_available.add(entry_policy)

        strategic_target_rank=d.get("strategic_target_rank")
        try:
            if strategic_target_rank is not None:
                f.strategic_target_rank.append(int(strategic_target_rank))
                f.strategic_target_available=True
        except (TypeError,ValueError,OverflowError):
            pass

        rejected=d.get("entry_reference_rejected")
        if isinstance(rejected,list):
            current=_finite(d.get("current_price")); invalidation=_finite(c.get("invalidation_level")); direction=str(c.get("direction") or "").upper()
            for item in rejected:
                if not isinstance(item,Mapping): continue
                price=_finite(item.get("price"))
                if price is None:
                    f.entry_rejections["INVALID_REFERENCE_PRICE"]+=1; continue
                beyond=invalidation is not None and ((direction=="LONG" and price<=invalidation) or (direction=="SHORT" and price>=invalidation))
                if beyond:
                    f.entry_rejections["REFERENCE_BEYOND_INVALIDATION"]+=1; continue
                crossed=current is not None and ((direction=="LONG" and price>current) or (direction=="SHORT" and price<current))
                f.entry_rejections["REFERENCE_ALREADY_CROSSED_FAVORABLY" if crossed else "OTHER_NON_PASSIVE_REFERENCE"]+=1

    @staticmethod
    def _distribution(values:list[float])->Dict[str,Any]:
        if not values: return {"count":0,"mean":None,"median":None,"p25":None,"p75":None,"min":None,"max":None}
        return {"count":len(values),"mean":round(statistics.fmean(values),6),"median":round(statistics.median(values),6),"p25":round(_percentile(values,.25) or 0,6),"p75":round(_percentile(values,.75) or 0,6),"min":round(min(values),6),"max":round(max(values),6)}

    def to_dict(self)->Dict[str,Any]:
        """Return only active S/R-path engineering observability.

        v23.13 intentionally stops exporting the old playbook/regime/feature
        attribution matrices.  The backtest should explain failed S/R reactions
        from actual price paths, not from a model pretending to classify many
        abstract market concepts reliably.
        """
        fs=list(self._facts.values())
        count=lambda name:sum(bool(getattr(f,name)) for f in fs)
        blockers=Counter(f.blocker() for f in fs)

        entry_policy_unique=Counter()
        for fact in fs:
            for policy in fact.entry_policies:
                entry_policy_unique[policy]+=1

        setup_ready=[f for f in fs if f.setup_ready]
        evidence_qualified=[f for f in setup_ready if f.evidence_ok]
        evidence_rr_pass=[f for f in evidence_qualified if f.rr_pass]
        evidence_plan_feasible=[f for f in evidence_qualified if f.plan_feasible]
        evidence_actionable=[f for f in evidence_qualified if f.actionable]

        sr_confirmation_mix=Counter()
        sr_confirmation_actionable_mix=Counter()
        for fact in fs:
            for kind in fact.sr_confirmation_types:
                sr_confirmation_mix[kind]+=1
                if fact.actionable:
                    sr_confirmation_actionable_mix[kind]+=1

        return {
            "version":OBSERVABILITY_VERSION,
            "funnel":{
                "internal_unique_candidates":len(fs),
                "ever_setup_ready":count("setup_ready"),
                "ever_price_action_confirmed":count("price_confirmed"),
                "ever_passive_limit_ready":count("passive_ready"),
                "ever_evidence_sufficient":count("evidence_ok"),
                "ever_planner_seen":count("planner_seen"),
                "ever_entry_reference_available":count("entry_reference"),
                "ever_entry_executable":count("entry_executable"),
                "ever_stop_valid":count("stop_valid"),
                "ever_target_available":count("target_available"),
                "ever_rr_pass":count("rr_pass"),
                "ever_risk_pass":count("risk_pass"),
                "ever_plan_feasible":count("plan_feasible"),
                "ever_actionable":count("actionable"),
            },
            "sequential_funnel":{
                "internal_unique_candidates":len(fs),
                "setup_ready":len(setup_ready),
                "evidence_sufficient":len(evidence_qualified),
                "evidence_sufficient_rr_pass":len(evidence_rr_pass),
                "evidence_sufficient_plan_feasible":len(evidence_plan_feasible),
                "evidence_sufficient_actionable":len(evidence_actionable),
            },
            "primary_blocker_counts":dict(blockers),
            "entry_policy_unique_candidate_distribution":dict(entry_policy_unique),
            "sr_native_confirmation":{
                "candidates":len(fs),
                "touch_seen":sum(f.sr_touch_seen for f in fs),
                "confirmation_seen":sum(f.sr_confirmation_seen for f in fs),
                "confirmation_type_unique_candidates":dict(sr_confirmation_mix),
                "confirmation_type_actionable_candidates":dict(sr_confirmation_actionable_mix),
                "passive_ready":sum(f.passive_ready for f in fs),
                "actionable":sum(f.actionable for f in fs),
            },
            "timing":{k:v.summary() for k,v in sorted(self._timings.items())},
        }


def _walk_components(root:Any)->Iterable[Any]:
    queue=[root]; seen=set(); depth={id(root):0}
    while queue:
        obj=queue.pop(0); oid=id(obj)
        if oid in seen: continue
        seen.add(oid); yield obj
        d=depth.get(oid,0)
        if d>=3: continue
        raw=getattr(obj,"__dict__",None)
        if not isinstance(raw,dict): continue
        for value in raw.values():
            if value is None or isinstance(value,(str,int,float,bool,bytes,dict,list,tuple,set)): continue
            mod=str(getattr(value.__class__,"__module__", ""))
            name=str(getattr(value.__class__,"__name__", ""))
            # RecommendationEngine owns both engine.* components and an agent
            # brain/planning facade.  Traverse only known project components;
            # never descend into pandas/provider internals.
            if mod.startswith("engine.") or name in {"KOLBrain", "SetupScreener"}:
                queue.append(value); depth[id(value)]=d+1


def _wrap_bound(obj:Any,name:str,registry:CandidateFunnelRegistry,kind:str)->bool:
    key=(id(obj),name)
    if key in registry._wrapped_ids: return False
    original=getattr(obj,name,None)
    if not callable(original): return False
    if kind=="planner":
        def wrapped(candidate:Any,*args:Any,**kwargs:Any)->Any:
            started=time.perf_counter(); result=original(candidate,*args,**kwargs); registry.add_timing("planner_build",time.perf_counter()-started); registry.observe_plan_build(candidate,result); return result
    elif kind=="scorer":
        def wrapped(candidate:Any,*args:Any,**kwargs:Any)->Any:
            started=time.perf_counter(); result=original(candidate,*args,**kwargs); registry.add_timing("evidence_score",time.perf_counter()-started); registry.observe_evidence(candidate,result); return result
    elif kind=="screener":
        def wrapped(*args:Any,**kwargs:Any)->Any:
            started=time.perf_counter(); result=original(*args,**kwargs); registry.add_timing("screener_screen_candidates",time.perf_counter()-started); return result
    elif kind=="setup_screen":
        def wrapped(*args:Any,**kwargs:Any)->Any:
            started=time.perf_counter(); result=original(*args,**kwargs); registry.add_timing("setup_screener_screen",time.perf_counter()-started); return result
    elif kind=="brain":
        def wrapped(*args:Any,**kwargs:Any)->Any:
            started=time.perf_counter(); result=original(*args,**kwargs); registry.add_timing("brain_formulate_plan",time.perf_counter()-started); return result
    else: return False
    setattr(obj,name,wrapped); registry._wrapped_ids.add(key); return True


def attach_observability(engine:Any, registry:CandidateFunnelRegistry)->CandidateFunnelRegistry:
    if registry.evidence_threshold is None:
        registry.evidence_threshold=_finite(getattr(engine,"minimum_swing_evidence_score",None))
    for obj in _walk_components(engine):
        mod=str(getattr(obj.__class__,"__module__", ""))
        name=str(getattr(obj.__class__,"__name__", ""))
        if mod.endswith("cryptokolagent.strategies.swing.trade_planner") or name=="SwingTradePlanner": _wrap_bound(obj,"build",registry,"planner")
        if mod.endswith("engine.scorers.swing") or name=="SwingEvidenceScorer": _wrap_bound(obj,"score",registry,"scorer")
        if mod.endswith("cryptokolagent.strategies.swing.candidate_screener") or name=="SwingScreener": _wrap_bound(obj,"screen_candidates",registry,"screener")
        if name=="SetupScreener": _wrap_bound(obj,"screen",registry,"setup_screen")
        if name=="KOLBrain": _wrap_bound(obj,"formulate_plan",registry,"brain")
    return registry


def timed_recommend(engine:Any, registry:CandidateFunnelRegistry, *args:Any, **kwargs:Any)->Any:
    # Re-scan in case an engine component was lazily created after attachment.
    attach_observability(engine,registry)
    started=time.perf_counter(); result=engine.recommend_from_frames(*args,**kwargs); registry.add_timing("recommendation_total",time.perf_counter()-started); registry.observe_recommendation(result); return result


__all__=["OBSERVABILITY_VERSION","CandidateFunnelRegistry","attach_observability","timed_recommend"]
