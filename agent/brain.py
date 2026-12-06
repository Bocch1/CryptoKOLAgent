# agent/brain.py

"""LLM explanation layer.

Brain 在最新架构中只负责解释已经完成的 Recommendation。

严格禁止 Brain：
- 创建 Candidate
- 判断市场方向
- 判断 WATCH / ACTIONABLE / NO_TRADE
- 构造 TradePlan
- 修改 LONG / SHORT / WAIT
- 修改 entry / stop / target
- 修改 RR
- 修改 position size
- 调用 RiskManager
- 调用任何 Planner
- 因 LLM 输出改变确定性交易结果

唯一允许的数据流：

RecommendationEngine
        ↓
RecommendationResult
        ↓
KOLBrain
        ↓
Explanation

交易决策必须在进入 Brain 之前已经完全确定。
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional
from cryptokolagent.locale import explanation_language_instruction

from agent.schemas import RecommendationResult
from config.settings import (
    check_api_key_validity,
    settings,
)


def _json_default(
    value: Any,
) -> str:
    """JSON 序列化兜底。

    Brain 只负责说明，因此这里不会尝试解释
    或转换任何交易语义。
    """

    if hasattr(
        value,
        "item",
    ):
        try:
            return str(
                value.item()
            )
        except Exception:
            pass

    return str(
        value
    )


def _reason_text(
    reason_codes: list[str],
) -> str:
    if not reason_codes:
        return ""

    return ", ".join(
        str(code)
        for code in reason_codes
        if str(code).strip()
    )


def _candidate_summary(
    result: RecommendationResult,
) -> str:
    """生成不依赖 LLM 的 Candidate 说明。"""

    candidate = result.candidate

    if candidate is None:
        return ""

    parts: list[str] = [
        (
            "候选方向 "
            f"{candidate.direction}"
        ),
        (
            "候选阶段 "
            f"{candidate.stage}"
        ),
    ]

    playbook = getattr(
        candidate,
        "playbook",
        None,
    )

    if playbook:
        parts.append(
            f"Playbook {playbook}"
        )

    evidence = getattr(
        candidate,
        "evidence",
        None,
    )

    if evidence is not None:
        parts.append(
            (
                "Evidence "
                f"{float(evidence.total_score):.3f}"
            )
        )

    return "；".join(
        parts
    )


def _plan_summary(
    result: RecommendationResult,
) -> str:
    """生成确定性 TradePlan 的只读摘要。"""

    plan = result.plan

    if plan is None:
        return ""

    action = plan.plan

    targets = ", ".join(
        f"{float(value):g}"
        for value in (
            action.take_profit_targets
            or []
        )
    )

    entry_zone = " - ".join(
        f"{float(value):g}"
        for value in (
            action.entry_zone
            or []
        )
    )

    return (
        f"方向 {action.action}；"
        f"入场区间 {entry_zone}；"
        f"计划入场 {float(action.entry_target):g}；"
        f"止损 {float(action.stop_loss):g}；"
        f"目标 {targets}；"
        f"RR {float(action.risk_reward_ratio):.3f}"
    )


def _deterministic_explanation(
    result: RecommendationResult,
) -> str:
    """LLM 不可用时的确定性说明。

    这里根据已经存在的 RecommendationResult
    组织语言，但不重新计算任何业务状态。
    """

    state = result.state

    reasons = _reason_text(
        result.reason_codes
    )

    candidate_text = (
        _candidate_summary(
            result
        )
    )

    plan_text = (
        _plan_summary(
            result
        )
    )

    pieces: list[str] = []

    if state == "ACTIONABLE":
        pieces.append(
            "当前推荐状态为 ACTIONABLE。"
        )

    elif state == "WATCH":
        pieces.append(
            "当前存在有效 Swing 候选，但推荐状态仍为 WATCH。"
        )

    else:
        pieces.append(
            "当前推荐状态为 NO_TRADE。"
        )

    if candidate_text:
        pieces.append(
            candidate_text + "。"
        )

    if plan_text:
        pieces.append(
            plan_text + "。"
        )

    if reasons:
        pieces.append(
            "原因代码："
            + reasons
            + "。"
        )

    if result.message:
        pieces.append(
            str(
                result.message
            ).strip()
        )

    return " ".join(
        piece
        for piece in pieces
        if piece
    ).strip()


def _build_explanation_payload(
    result: RecommendationResult,
) -> Dict[str, Any]:
    """构造给 LLM 的只读 payload。

    这里故意明确拆字段，
    而不是把整个内部上下文交给 LLM。

    LLM 可以看到交易参数用于解释，
    但没有任何参数写回路径。
    """

    payload: Dict[
        str,
        Any,
    ] = {
        "symbol": (
            result.request.symbol
        ),
        "strategy_style": (
            result.request.strategy_style
        ),
        "market_type": (
            result.request.market_type
        ),
        "recommendation_state": (
            result.state
        ),
        "action": (
            result.action
        ),
        "reason_codes": list(
            result.reason_codes
        ),
        "message": (
            result.message
        ),
        "generated_at": (
            result.generated_at
        ),
    }

    if (
        result.candidate
        is not None
    ):
        candidate = (
            result.candidate
        )

        candidate_payload: Dict[
            str,
            Any,
        ] = {
            "candidate_id": (
                candidate.candidate_id
            ),
            "direction": (
                candidate.direction
            ),
            "stage": (
                candidate.stage
            ),
            "created_at": (
                candidate.created_at
            ),
            "updated_at": (
                candidate.updated_at
            ),
            "expires_at": (
                candidate.expires_at
            ),
            "reason_codes": list(
                candidate.reason_codes
            ),
            "strategy_version": (
                candidate.strategy_version
            ),
        }

        playbook = getattr(
            candidate,
            "playbook",
            None,
        )

        if playbook:
            candidate_payload[
                "playbook"
            ] = playbook

        evidence = getattr(
            candidate,
            "evidence",
            None,
        )

        if evidence is not None:
            candidate_payload[
                "evidence"
            ] = {
                "total_score": (
                    evidence.total_score
                ),
                "confidence": (
                    evidence.confidence
                ),
                "components": dict(
                    evidence.components
                ),
                "evidence": list(
                    evidence.evidence
                ),
                "warnings": list(
                    evidence.warnings
                ),
            }

        payload[
            "candidate"
        ] = candidate_payload

    if result.plan is not None:
        plan = result.plan

        payload[
            "trade_plan"
        ] = {
            "candidate_id": (
                plan.candidate_id
            ),
            "strategy_version": (
                plan.strategy_version
            ),
            "action": (
                plan.plan.action
            ),
            "order_type": (
                plan.plan.order_type
            ),
            "entry_zone": list(
                plan.plan.entry_zone
            ),
            "entry_target": (
                plan.plan.entry_target
            ),
            "entry_mode": (
                plan.plan.entry_mode
            ),
            "stop_loss": (
                plan.plan.stop_loss
            ),
            "take_profit_targets": list(
                plan.plan.take_profit_targets
            ),
            "risk_reward_ratio": (
                plan.plan.risk_reward_ratio
            ),
            "invalidation_condition": (
                plan.plan.invalidation_condition
            ),
            "market_type": (
                plan.plan.market_type
            ),
            "margin_mode": (
                plan.plan.margin_mode
            ),
            "leverage": (
                plan.plan.leverage
            ),
            "metrics": (
                plan.metrics.model_dump()
            ),
        }

        if (
            plan.risk_metrics
            is not None
        ):
            payload[
                "trade_plan"
            ][
                "risk_metrics"
            ] = (
                plan
                .risk_metrics
                .model_dump()
            )

    return payload


def _system_prompt() -> str:
    """Brain 的固定安全边界。

    Prompt 不包含任何交易生成指令。
    """

    return """
你是交易推荐系统的解释层。

上游确定性 RecommendationEngine 已经完成全部交易决策。

你只能解释输入中的既有结果，不能重新分析或修改交易计划。

严格规则：

1. recommendation_state 是最终状态，不得修改。
2. action 是最终方向，不得修改。
3. candidate stage 不得修改。
4. entry_zone 不得修改。
5. entry_target 不得修改。
6. stop_loss 不得修改。
7. take_profit_targets 不得修改。
8. risk_reward_ratio 不得修改或重新计算。
9. leverage、position size、risk metrics 不得修改。
10. 不得因为你认为交易好或不好而改变任何状态。
11. 不得创造输入中不存在的技术指标、事件、价格或结论。
12. NO_TRADE 必须解释为什么没有推荐，而不是自行寻找新机会。
13. WATCH 必须解释当前候选正在等待什么，而不是将其升级为交易。
14. ACTIONABLE 只能解释已有 TradePlan，不得优化它。
15. 如果信息不足，只说明信息不足。
16. 不输出新的交易参数。
17. 不输出 BUY、SELL、LONG、SHORT 建议之外的重新决策。
18. 不调用任何外部信息。

只返回 JSON：

{
  "explanation": "面向用户的简洁专业解释"
}
""".strip()


class KOLBrain:
    """Recommendation explanation service.

    该类不是 Planner、Scorer、RiskManager
    或 RecommendationEngine。

    它没有任何修改交易决策的接口。
    """

    def __init__(
        self,
    ) -> None:
        self.client = None

    @staticmethod
    def _llm_enabled(
        result: RecommendationResult,
    ) -> bool:
        """判断是否启用解释型 LLM。

        这里只决定是否生成自然语言说明，
        不影响 Recommendation 本身。
        """

        style = (
            result
            .request
            .strategy_style
        )

        if style == "SWING":
            return bool(
                getattr(
                    settings,
                    (
                        "SWING_LLM_"
                        "EXPLANATION_ENABLED"
                    ),
                    False,
                )
            )

        return bool(
            getattr(
                settings,
                "LLM_EXPLANATION_ENABLED",
                False,
            )
        )

    def _get_client(
        self,
    ):
        """延迟初始化 LLM client。

        openai 仍然不是 Swing
        推荐算法的硬依赖。
        """

        if self.client is not None:
            return self.client

        from openai import OpenAI

        check_api_key_validity()

        self.client = OpenAI(
            api_key=(
                settings.LLM_API_KEY
            ),
            base_url=(
                settings.LLM_BASE_URL
            ),
        )

        return self.client

    def explain_recommendation(
        self,
        result: RecommendationResult,
        *,
        use_llm: Optional[
            bool
        ] = None,
    ) -> str:
        """解释 Recommendation。

        输入和输出边界：

        输入：
            已经完成决策的 RecommendationResult

        输出：
            explanation 字符串

        本函数不会：
            - 修改 result
            - 返回新的 TradePlan
            - 返回新的 Candidate
            - 返回新的 action/state
        """

        fallback = (
            _deterministic_explanation(
                result
            )
        )

        enabled = (
            self._llm_enabled(
                result
            )
            if use_llm is None
            else bool(
                use_llm
            )
        )

        if not enabled:
            return fallback

        try:
            client = (
                self._get_client()
            )

            payload = (
                _build_explanation_payload(
                    result
                )
            )

            response = (
                client
                .chat
                .completions
                .create(
                    model=(
                        settings.LLM_MODEL
                    ),
                    messages=[
                        {
                            "role": (
                                "system"
                            ),
                            "content": (
                                _system_prompt() + "\n" + explanation_language_instruction()
                            ),
                        },
                        {
                            "role": (
                                "user"
                            ),
                            "content": (
                                json.dumps(
                                    payload,
                                    ensure_ascii=False,
                                    indent=2,
                                    default=(
                                        _json_default
                                    ),
                                )
                            ),
                        },
                    ],
                    response_format={
                        "type": (
                            "json_object"
                        )
                    },
                    temperature=0.1,
                )
            )

            content = (
                response
                .choices[0]
                .message
                .content
            )

            parsed = json.loads(
                content or "{}"
            )

            if not isinstance(
                parsed,
                dict,
            ):
                return fallback

            explanation = (
                parsed.get(
                    "explanation"
                )
            )

            if not isinstance(
                explanation,
                str,
            ):
                return fallback

            explanation = (
                explanation.strip()
            )

            if not explanation:
                return fallback

            return explanation

        except Exception:
            # LLM 永远不能成为推荐结果的依赖。
            # Explanation 失败只退回确定性文本，
            # 不影响任何交易状态。
            return fallback

    def attach_explanation(
        self,
        result: RecommendationResult,
        *,
        use_llm: Optional[
            bool
        ] = None,
    ) -> RecommendationResult:
        """返回附带 explanation 的副本。

        只允许修改 explanation 字段。

        原始 RecommendationResult、
        Candidate 和 TradePlan 均保持不变。
        """

        explanation = (
            self.explain_recommendation(
                result,
                use_llm=use_llm,
            )
        )

        return result.model_copy(
            update={
                "explanation": (
                    explanation
                )
            },
            deep=True,
        )


__all__ = [
    "KOLBrain",
]
