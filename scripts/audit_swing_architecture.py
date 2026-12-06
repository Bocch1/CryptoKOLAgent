# scripts/audit_swing_architecture.py

"""Audit Swing architecture boundaries after the unified-engine refactor.

目标架构：

    Market Data
        ↓
    Swing Features
        ↓
    Market State
        ↓
    Structure Events
        ↓
    Swing Candidate
        ↓
    Evidence Scorer
        ↓
    Trade Planner
        ↓
    RecommendationEngine
        ↓
    Portfolio / Runtime / API / CLI / Backtest

核心 ownership：

    engine/indicators/swing_features.py
        facts only

    engine/screeners/swing.py
        structure events + candidate lifecycle

    engine/scorers/swing.py
        evidence only

    engine/planners/swing.py
        trade geometry / RR / cost / risk

    engine/recommendation_engine.py
        sole Recommendation state authority

    engine/portfolio/allocator.py
        portfolio approval only

    engine/evaluators/swing.py
        future execution simulation only

    agent/brain.py
        explanation only

    formatters/*
        representation only

    main.py / web/api.py / runtime / backtest / diagnose
        public orchestration through RecommendationEngine

本审计器与旧版本的重要区别：

1. 不再用 `"rr" in source_line` 之类 substring heuristic。
   因此不会把：
       current
       curr_bar
       array
   错判成 RR gate。

2. Formatter 读取：
       result.action
       result.state
   不属于 decision write。

3. Evaluator 写 execution status：
       STOPPED_OUT
       TARGET_HIT
   不属于 Recommendation state write。

4. Candidate stage：
       DETECTED
       DEVELOPING
       CONFIRMED
   与 Recommendation state：
       NO_TRADE
       WATCH
       ACTIONABLE
   明确分离。

5. 主要检查：
       - forbidden imports
       - forbidden contracts
       - legacy fields
       - direct strategy bypass
       - RecommendationResult ownership
       - parse failures
       - entrypoint routing
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Optional


ROOT_DIR = (
    Path(__file__)
    .resolve()
    .parent
    .parent
)

DEFAULT_REPORT_PATH = (
    ROOT_DIR
    / "architecture_audit_report.json"
)


# ---------------------------------------------------------------------------
# Audit contract
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Finding:
    severity: str

    code: str

    file: str

    line: int

    message: str

    symbol: str = ""

    evidence: str = ""


@dataclass
class ModuleInfo:
    path: Path

    relative_path: str

    module: str

    source: str

    tree: Optional[ast.AST]

    imports: set[str]

    parse_error: str = ""


SEVERITY_ORDER = {
    "HIGH": 0,
    "MEDIUM": 1,
    "LOW": 2,
}


# ---------------------------------------------------------------------------
# Source discovery
# ---------------------------------------------------------------------------


IGNORED_DIRECTORIES = {
    ".git",
    ".idea",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    "build",
    "dist",
}


def discover_python_files(
    root: Path,
) -> list[Path]:
    files: list[Path] = []

    for path in root.rglob(
        "*.py"
    ):
        if any(
            part in IGNORED_DIRECTORIES
            for part in path.parts
        ):
            continue

        files.append(
            path
        )

    return sorted(
        files
    )


def module_name(
    root: Path,
    path: Path,
) -> str:
    relative = (
        path.relative_to(
            root
        )
    )

    parts = list(
        relative.with_suffix(
            ""
        ).parts
    )

    if (
        parts
        and parts[-1]
        == "__init__"
    ):
        parts = parts[:-1]

    return ".".join(
        parts
    )


# ---------------------------------------------------------------------------
# AST helpers
# ---------------------------------------------------------------------------


def safe_unparse(
    node: ast.AST,
) -> str:
    try:
        return ast.unparse(
            node
        )
    except Exception:
        return ""


def root_name(
    node: ast.AST,
) -> str:
    """Return dotted name for Name / Attribute expressions."""

    parts: list[str] = []

    current: Optional[
        ast.AST
    ] = node

    while isinstance(
        current,
        ast.Attribute,
    ):
        parts.append(
            current.attr
        )

        current = (
            current.value
        )

    if isinstance(
        current,
        ast.Name,
    ):
        parts.append(
            current.id
        )

    return ".".join(
        reversed(
            parts
        )
    )


def imported_modules(
    tree: ast.AST,
) -> set[str]:
    result: set[str] = set()

    for node in ast.walk(
        tree
    ):
        if isinstance(
            node,
            ast.Import,
        ):
            for alias in node.names:
                result.add(
                    alias.name
                )

        elif isinstance(
            node,
            ast.ImportFrom,
        ):
            if node.module:
                result.add(
                    node.module
                )

    return result


def import_matches(
    imports: Iterable[str],
    prefix: str,
) -> bool:
    return any(
        module == prefix
        or module.startswith(
            prefix + "."
        )
        for module
        in imports
    )


def identifier_nodes(
    tree: ast.AST,
) -> Iterable[
    tuple[
        str,
        int,
    ]
]:
    """Yield exact Python identifiers.

    This deliberately avoids substring matching.
    """

    for node in ast.walk(
        tree
    ):
        if isinstance(
            node,
            ast.Name,
        ):
            yield (
                node.id,
                getattr(
                    node,
                    "lineno",
                    0,
                ),
            )

        elif isinstance(
            node,
            ast.Attribute,
        ):
            yield (
                node.attr,
                getattr(
                    node,
                    "lineno",
                    0,
                ),
            )

        elif isinstance(
            node,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
            ),
        ):
            yield (
                node.name,
                getattr(
                    node,
                    "lineno",
                    0,
                ),
            )

        elif isinstance(
            node,
            ast.arg,
        ):
            yield (
                node.arg,
                getattr(
                    node,
                    "lineno",
                    0,
                ),
            )


def call_nodes(
    tree: ast.AST,
    function_name: str,
) -> Iterable[ast.Call]:
    for node in ast.walk(
        tree
    ):
        if not isinstance(
            node,
            ast.Call,
        ):
            continue

        name = root_name(
            node.func
        )

        if (
            name == function_name
            or name.endswith(
                "."
                + function_name
            )
        ):
            yield node


def assignment_targets(
    node: ast.AST,
) -> list[
    tuple[
        str,
        int,
    ]
]:
    result: list[
        tuple[
            str,
            int,
        ]
    ] = []

    targets: list[
        ast.AST
    ] = []

    if isinstance(
        node,
        ast.Assign,
    ):
        targets.extend(
            node.targets
        )

    elif isinstance(
        node,
        ast.AnnAssign,
    ):
        targets.append(
            node.target
        )

    elif isinstance(
        node,
        ast.AugAssign,
    ):
        targets.append(
            node.target
        )

    for target in targets:
        for child in ast.walk(
            target
        ):
            if isinstance(
                child,
                ast.Attribute,
            ):
                result.append(
                    (
                        root_name(
                            child
                        ),
                        getattr(
                            child,
                            "lineno",
                            0,
                        ),
                    )
                )

            elif isinstance(
                child,
                ast.Name,
            ):
                result.append(
                    (
                        child.id,
                        getattr(
                            child,
                            "lineno",
                            0,
                        ),
                    )
                )

    return result


def dict_string_keys(
    tree: ast.AST,
) -> Iterable[
    tuple[
        str,
        int,
    ]
]:
    for node in ast.walk(
        tree
    ):
        if not isinstance(
            node,
            ast.Dict,
        ):
            continue

        for key in node.keys:
            if (
                isinstance(
                    key,
                    ast.Constant,
                )
                and isinstance(
                    key.value,
                    str,
                )
            ):
                yield (
                    key.value,
                    getattr(
                        key,
                        "lineno",
                        getattr(
                            node,
                            "lineno",
                            0,
                        ),
                    ),
                )


# ---------------------------------------------------------------------------
# Module loading
# ---------------------------------------------------------------------------


def load_modules(
    root: Path,
) -> dict[
    str,
    ModuleInfo,
]:
    modules: dict[
        str,
        ModuleInfo,
    ] = {}

    for path in discover_python_files(
        root
    ):
        relative = str(
            path.relative_to(
                root
            )
        ).replace(
            "\\",
            "/",
        )

        module = module_name(
            root,
            path,
        )

        try:
            source = (
                path.read_text(
                    encoding="utf-8"
                )
            )

        except Exception as exc:
            modules[
                module
            ] = ModuleInfo(
                path=path,
                relative_path=relative,
                module=module,
                source="",
                tree=None,
                imports=set(),
                parse_error=(
                    f"READ_ERROR: "
                    f"{type(exc).__name__}: "
                    f"{exc}"
                ),
            )

            continue

        try:
            tree = ast.parse(
                source,
                filename=(
                    relative
                ),
            )

        except SyntaxError as exc:
            modules[
                module
            ] = ModuleInfo(
                path=path,
                relative_path=relative,
                module=module,
                source=source,
                tree=None,
                imports=set(),
                parse_error=(
                    f"{exc.msg} "
                    f"(line {exc.lineno})"
                ),
            )

            continue

        modules[
            module
        ] = ModuleInfo(
            path=path,
            relative_path=relative,
            module=module,
            source=source,
            tree=tree,
            imports=(
                imported_modules(
                    tree
                )
            ),
        )

    return modules


# ---------------------------------------------------------------------------
# Finding utilities
# ---------------------------------------------------------------------------


def add_finding(
    findings: list[Finding],
    *,
    severity: str,
    code: str,
    info: ModuleInfo,
    line: int = 0,
    message: str,
    symbol: str = "",
    evidence: str = "",
) -> None:
    findings.append(
        Finding(
            severity=(
                severity
            ),
            code=(
                code
            ),
            file=(
                info.relative_path
            ),
            line=int(
                line
                or 0
            ),
            message=(
                message
            ),
            symbol=(
                symbol
            ),
            evidence=(
                evidence
            ),
        )
    )


def find_exact_identifiers(
    info: ModuleInfo,
    names: set[str],
) -> list[
    tuple[
        str,
        int,
    ]
]:
    if info.tree is None:
        return []

    found: list[
        tuple[
            str,
            int,
        ]
    ] = []

    for (
        identifier,
        line,
    ) in identifier_nodes(
        info.tree
    ):
        if identifier in names:
            found.append(
                (
                    identifier,
                    line,
                )
            )

    return found


def find_dict_keys(
    info: ModuleInfo,
    names: set[str],
) -> list[
    tuple[
        str,
        int,
    ]
]:
    if info.tree is None:
        return []

    return [
        (
            key,
            line,
        )
        for (
            key,
            line,
        ) in dict_string_keys(
            info.tree
        )
        if key in names
    ]


# ---------------------------------------------------------------------------
# Global legacy-contract audit
# ---------------------------------------------------------------------------


SWING_RELEVANT_PREFIXES = (
    "agent.",
    "engine.",
    "formatters.",
    "web.",
    "scripts.",
)

SWING_RELEVANT_FILES = {
    "main.py",
}


LEGACY_IDENTIFIERS = {
    "include_watch",
    "signal_state",
    "candidate_state",
    "deterministic_trade_setup",
    "structure_event_id",
    "structure_event_type",
    "build_swing_plan",
    "mark_zone_failed",
}


LEGACY_ATTRIBUTE_PATTERNS = {
    r"\bcandidate\.event_id\b":
        "candidate.event_id",

    r"\bcandidate\.score\b":
        "candidate.score",

    r"\bcandidate\.risk_reward_ratio\b":
        "candidate.risk_reward_ratio",

    r"\bplan\.plan\.risk_metrics\b":
        "plan.plan.risk_metrics",
}


def is_swing_relevant(
    info: ModuleInfo,
) -> bool:
    if (
        info.relative_path
        in SWING_RELEVANT_FILES
    ):
        return True

    if info.module.startswith(
        SWING_RELEVANT_PREFIXES
    ):
        # Intraday implementation is intentionally
        # outside the current Swing migration scope.
        if (
            "intraday"
            in info.module.lower()
        ):
            return False

        return True

    return False


def audit_legacy_contracts(
    info: ModuleInfo,
    findings: list[Finding],
) -> None:
    if (
        info.tree is None
        or not is_swing_relevant(
            info
        )
    ):
        return

    # Audit script itself contains the legacy words
    # intentionally as rule definitions.
    if (
        info.module
        == "scripts.audit_swing_architecture"
    ):
        return

    # Contract tests may intentionally assert that
    # legacy fields no longer exist.
    if (
        info.module
        == "scripts.test_swing_engine"
    ):
        return

    found = (
        find_exact_identifiers(
            info,
            LEGACY_IDENTIFIERS,
        )
    )

    found.extend(
        find_dict_keys(
            info,
            LEGACY_IDENTIFIERS,
        )
    )

    deduped = sorted(
        set(
            found
        ),
        key=lambda item: (
            item[1],
            item[0],
        ),
    )

    for (
        identifier,
        line,
    ) in deduped:
        add_finding(
            findings,
            severity="HIGH",
            code="LEGACY_CONTRACT_IDENTIFIER",
            info=info,
            line=line,
            symbol=identifier,
            message=(
                "检测到已废弃 Swing contract: "
                f"{identifier}"
            ),
        )

    for (
        pattern,
        label,
    ) in LEGACY_ATTRIBUTE_PATTERNS.items():
        match = re.search(
            pattern,
            info.source,
        )

        if match is None:
            continue

        line = (
            info.source[
                : match.start()
            ].count(
                "\n"
            )
            + 1
        )

        add_finding(
            findings,
            severity="HIGH",
            code="LEGACY_ATTRIBUTE_ACCESS",
            info=info,
            line=line,
            symbol=label,
            message=(
                "检测到旧字段访问: "
                f"{label}"
            ),
            evidence=(
                match.group(
                    0
                )
            ),
        )


# ---------------------------------------------------------------------------
# Ownership rules
# ---------------------------------------------------------------------------


def audit_feature_layer(
    info: ModuleInfo,
    findings: list[Finding],
) -> None:
    if (
        info.relative_path.replace("\\", "/")
        != "src/cryptokolagent/analysis/indicators/swing_features.py"
        or info.tree is None
    ):
        return

    forbidden_imports = {
        "engine.screeners",
        "engine.scorers",
        "engine.planners",
        "engine.recommendation_engine",
        "engine.risk_manager",
        "engine.portfolio",
        "engine.evaluators",
    }

    for prefix in forbidden_imports:
        if import_matches(
            info.imports,
            prefix,
        ):
            add_finding(
                findings,
                severity="HIGH",
                code="FEATURE_LAYER_DEPENDENCY_VIOLATION",
                info=info,
                message=(
                    "Swing feature layer 不得依赖 "
                    f"{prefix}"
                ),
            )

    forbidden = {
        "minimum_rr",
        "min_rr",
        "risk_reward_ratio",
        "gross_rr",
        "net_rr",
        "target_space_score",
        "actionable",
        "signal_state",
        "candidate_state",
        "take_profit_targets",
        "position_quantity",
    }

    for (
        identifier,
        line,
    ) in find_exact_identifiers(
        info,
        forbidden,
    ):
        add_finding(
            findings,
            severity="HIGH",
            code="FEATURE_LAYER_DECISION_FIELD",
            info=info,
            line=line,
            symbol=identifier,
            message=(
                "Swing feature layer 只能输出事实，"
                f"不得包含 {identifier}"
            ),
        )


def audit_screener_layer(
    info: ModuleInfo,
    findings: list[Finding],
) -> None:
    if (
        info.relative_path.replace("\\", "/")
        != "src/cryptokolagent/strategies/swing/candidate_screener.py"
        or info.tree is None
    ):
        return

    forbidden_imports = {
        "engine.planners",
        "engine.risk_manager",
        "engine.recommendation_engine",
        "engine.portfolio",
        "engine.evaluators",
    }

    for prefix in forbidden_imports:
        if import_matches(
            info.imports,
            prefix,
        ):
            add_finding(
                findings,
                severity="HIGH",
                code="SCREENER_DEPENDENCY_VIOLATION",
                info=info,
                message=(
                    "Swing Screener 不得依赖 "
                    f"{prefix}"
                ),
            )

    forbidden_fields = {
        "minimum_rr",
        "min_rr",
        "risk_reward_ratio",
        "gross_rr",
        "net_rr",
        "take_profit_targets",
        "stop_loss",
        "risk_metrics",
        "position_quantity",
        "notional_usd",
        "target_space_score",
        "selected_leverage",
        "signal_state",
        "candidate_state",
        "plan_ready",
    }

    found = (
        find_exact_identifiers(
            info,
            forbidden_fields,
        )
    )

    found.extend(
        find_dict_keys(
            info,
            forbidden_fields,
        )
    )

    for (
        identifier,
        line,
    ) in sorted(
        set(
            found
        ),
        key=lambda item: (
            item[1],
            item[0],
        ),
    ):
        add_finding(
            findings,
            severity="HIGH",
            code="SCREENER_OWNS_TRADE_GEOMETRY",
            info=info,
            line=line,
            symbol=identifier,
            message=(
                "Swing Screener 只能负责 "
                "event/candidate lifecycle，"
                f"不得拥有 {identifier}"
            ),
        )


def audit_scorer_layer(
    info: ModuleInfo,
    findings: list[Finding],
) -> None:
    if (
        info.module
        != "engine.scorers.swing"
        or info.tree is None
    ):
        return

    forbidden_imports = {
        "engine.planners",
        "engine.risk_manager",
        "engine.recommendation_engine",
        "engine.portfolio",
        "engine.evaluators",
    }

    for prefix in forbidden_imports:
        if import_matches(
            info.imports,
            prefix,
        ):
            add_finding(
                findings,
                severity="HIGH",
                code="SCORER_DEPENDENCY_VIOLATION",
                info=info,
                message=(
                    "Evidence Scorer 不得依赖 "
                    f"{prefix}"
                ),
            )

    forbidden_fields = {
        "minimum_rr",
        "min_rr",
        "risk_reward_ratio",
        "gross_rr",
        "net_rr",
        "take_profit_targets",
        "stop_loss",
        "risk_metrics",
        "signal_state",
        "candidate_state",
        "plan_ready",
        "actionable",
    }

    found = (
        find_exact_identifiers(
            info,
            forbidden_fields,
        )
    )

    found.extend(
        find_dict_keys(
            info,
            forbidden_fields,
        )
    )

    for (
        identifier,
        line,
    ) in sorted(
        set(
            found
        ),
        key=lambda item: (
            item[1],
            item[0],
        ),
    ):
        add_finding(
            findings,
            severity="HIGH",
            code="SCORER_DECISION_VIOLATION",
            info=info,
            line=line,
            symbol=identifier,
            message=(
                "Evidence Scorer 只能输出 Evidence，"
                f"不得拥有 {identifier}"
            ),
        )

    for call in call_nodes(
        info.tree,
        "RecommendationResult",
    ):
        add_finding(
            findings,
            severity="HIGH",
            code="SCORER_CREATES_RECOMMENDATION",
            info=info,
            line=getattr(
                call,
                "lineno",
                0,
            ),
            message=(
                "Evidence Scorer 不得创建 RecommendationResult"
            ),
        )


def audit_planner_layer(
    info: ModuleInfo,
    findings: list[Finding],
) -> None:
    if (
        info.relative_path.replace("\\", "/")
        != "src/cryptokolagent/strategies/swing/trade_planner.py"
        or info.tree is None
    ):
        return

    forbidden_imports = {
        "engine.screeners",
        "engine.scorers",
        "engine.recommendation_engine",
        "engine.portfolio",
        "engine.evaluators",
    }

    for prefix in forbidden_imports:
        if import_matches(
            info.imports,
            prefix,
        ):
            add_finding(
                findings,
                severity="HIGH",
                code="PLANNER_DEPENDENCY_VIOLATION",
                info=info,
                message=(
                    "Swing Planner 不得重新调用 "
                    f"{prefix}"
                ),
            )

    forbidden_fields = {
        "signal_state",
        "candidate_state",
        "plan_ready",
        "include_watch",
        "deterministic_trade_setup",
        "directional_bias",
    }

    found = (
        find_exact_identifiers(
            info,
            forbidden_fields,
        )
    )

    found.extend(
        find_dict_keys(
            info,
            forbidden_fields,
        )
    )

    for (
        identifier,
        line,
    ) in sorted(
        set(
            found
        ),
        key=lambda item: (
            item[1],
            item[0],
        ),
    ):
        add_finding(
            findings,
            severity="HIGH",
            code="PLANNER_LEGACY_DECISION_INPUT",
            info=info,
            line=line,
            symbol=identifier,
            message=(
                "Swing Planner 必须从 Candidate 构造交易几何，"
                f"不得读取旧字段 {identifier}"
            ),
        )

    for call in call_nodes(
        info.tree,
        "RecommendationResult",
    ):
        add_finding(
            findings,
            severity="HIGH",
            code="PLANNER_CREATES_RECOMMENDATION",
            info=info,
            line=getattr(
                call,
                "lineno",
                0,
            ),
            message=(
                "Planner 不得创建 RecommendationResult"
            ),
        )


def audit_recommendation_engine(
    info: ModuleInfo,
    findings: list[Finding],
) -> None:
    if (
        info.module
        != "engine.recommendation_engine"
        or info.tree is None
    ):
        return

    # The unified engine must reach the Swing candidate,
    # scorer indirectly through candidate output,
    # and planner.
    required_imports = {
        "engine.screeners.swing",
        "engine.planners.swing",
    }

    for required in required_imports:
        if not import_matches(
            info.imports,
            required,
        ):
            add_finding(
                findings,
                severity="HIGH",
                code="RECOMMENDATION_ENGINE_MISSING_COMPONENT",
                info=info,
                message=(
                    "RecommendationEngine 缺少核心依赖 "
                    f"{required}"
                ),
            )

    calls = list(
        call_nodes(
            info.tree,
            "RecommendationResult",
        )
    )

    if not calls:
        add_finding(
            findings,
            severity="HIGH",
            code="RECOMMENDATION_ENGINE_NOT_AUTHORITY",
            info=info,
            message=(
                "RecommendationEngine 没有构造 "
                "RecommendationResult"
            ),
        )

    legacy = {
        "include_watch",
        "signal_state",
        "deterministic_trade_setup",
        "structure_event_id",
        "candidate_state",
    }

    found = (
        find_exact_identifiers(
            info,
            legacy,
        )
    )

    found.extend(
        find_dict_keys(
            info,
            legacy,
        )
    )

    for (
        identifier,
        line,
    ) in sorted(
        set(
            found
        ),
        key=lambda item: (
            item[1],
            item[0],
        ),
    ):
        add_finding(
            findings,
            severity="HIGH",
            code="RECOMMENDATION_ENGINE_LEGACY_CONTRACT",
            info=info,
            line=line,
            symbol=identifier,
            message=(
                "RecommendationEngine 仍引用旧 contract: "
                f"{identifier}"
            ),
        )


def audit_evaluator_layer(
    info: ModuleInfo,
    findings: list[Finding],
) -> None:
    if (
        info.relative_path.replace("\\", "/")
        != "src/cryptokolagent/strategies/swing/execution_evaluator.py"
        or info.tree is None
    ):
        return

    forbidden_imports = {
        "engine.screeners",
        "engine.scorers",
        "engine.planners",
        "engine.recommendation_engine",
        "engine.portfolio",
    }

    for prefix in forbidden_imports:
        if import_matches(
            info.imports,
            prefix,
        ):
            add_finding(
                findings,
                severity="HIGH",
                code="EVALUATOR_DEPENDENCY_VIOLATION",
                info=info,
                message=(
                    "Swing Evaluator 只能执行既有 TradePlan，"
                    f"不得依赖 {prefix}"
                ),
            )

    forbidden = {
        "include_watch",
        "signal_state",
        "candidate_state",
        "deterministic_trade_setup",
        "build_swing_plan",
    }

    for (
        identifier,
        line,
    ) in find_exact_identifiers(
        info,
        forbidden,
    ):
        add_finding(
            findings,
            severity="HIGH",
            code="EVALUATOR_STRATEGY_VIOLATION",
            info=info,
            line=line,
            symbol=identifier,
            message=(
                "Evaluator 不得重新执行策略逻辑: "
                f"{identifier}"
            ),
        )

    for call in call_nodes(
        info.tree,
        "RecommendationResult",
    ):
        add_finding(
            findings,
            severity="HIGH",
            code="EVALUATOR_CREATES_RECOMMENDATION",
            info=info,
            line=getattr(
                call,
                "lineno",
                0,
            ),
            message=(
                "Evaluator 不得创建 RecommendationResult"
            ),
        )


# ---------------------------------------------------------------------------
# Explanation / formatter purity
# ---------------------------------------------------------------------------


def audit_brain(
    info: ModuleInfo,
    findings: list[Finding],
) -> None:
    if (
        info.module
        != "agent.brain"
        or info.tree is None
    ):
        return

    forbidden_imports = {
        "engine.screeners",
        "engine.scorers",
        "engine.planners",
        "engine.risk_manager",
        "engine.recommendation_engine",
        "engine.portfolio",
        "engine.evaluators",
    }

    for prefix in forbidden_imports:
        if import_matches(
            info.imports,
            prefix,
        ):
            add_finding(
                findings,
                severity="HIGH",
                code="BRAIN_DECISION_DEPENDENCY",
                info=info,
                message=(
                    "Brain 只能解释 Recommendation，"
                    f"不得依赖 {prefix}"
                ),
            )

    forbidden = {
        "formulate_plan",
        "build_swing_plan",
        "risk_reward_ratio",
        "minimum_rr",
        "min_rr",
        "signal_state",
        "candidate_state",
    }

    for (
        identifier,
        line,
    ) in find_exact_identifiers(
        info,
        forbidden,
    ):
        add_finding(
            findings,
            severity="HIGH",
            code="BRAIN_DECISION_CONTRACT",
            info=info,
            line=line,
            symbol=identifier,
            message=(
                "Brain 必须为 explanation-only，"
                f"检测到 {identifier}"
            ),
        )

    for call in call_nodes(
        info.tree,
        "TradePlan",
    ):
        add_finding(
            findings,
            severity="HIGH",
            code="BRAIN_CREATES_TRADE_PLAN",
            info=info,
            line=getattr(
                call,
                "lineno",
                0,
            ),
            message=(
                "Brain 不得创建 TradePlan"
            ),
        )


def audit_formatter(
    info: ModuleInfo,
    findings: list[Finding],
) -> None:
    if (
        not info.module.startswith(
            "formatters."
        )
        or info.tree is None
    ):
        return

    forbidden_imports = {
        "engine.screeners",
        "engine.scorers",
        "engine.planners",
        "engine.risk_manager",
        "engine.recommendation_engine",
        "engine.portfolio",
        "engine.evaluators",
    }

    for prefix in forbidden_imports:
        if import_matches(
            info.imports,
            prefix,
        ):
            add_finding(
                findings,
                severity="HIGH",
                code="FORMATTER_DEPENDENCY_VIOLATION",
                info=info,
                message=(
                    "Formatter 只能表示已有结果，"
                    f"不得依赖 {prefix}"
                ),
            )

    for constructor in (
        "RecommendationResult",
        "TradePlan",
        "SwingCandidate",
        "EvidenceSnapshot",
    ):
        for call in call_nodes(
            info.tree,
            constructor,
        ):
            add_finding(
                findings,
                severity="HIGH",
                code="FORMATTER_CREATES_DOMAIN_OBJECT",
                info=info,
                line=getattr(
                    call,
                    "lineno",
                    0,
                ),
                symbol=constructor,
                message=(
                    "Formatter 不得创建新的 domain object: "
                    f"{constructor}"
                ),
            )

    # Reading result.action/result.state is legitimate.
    #
    # Only actual attribute writes are forbidden.
    for node in ast.walk(
        info.tree
    ):
        if not isinstance(
            node,
            (
                ast.Assign,
                ast.AnnAssign,
                ast.AugAssign,
            ),
        ):
            continue

        for (
            target,
            line,
        ) in assignment_targets(
            node
        ):
            if target.endswith(
                (
                    ".state",
                    ".action",
                    ".candidate",
                    ".plan",
                    ".direction",
                )
            ):
                add_finding(
                    findings,
                    severity="HIGH",
                    code="FORMATTER_MUTATES_DOMAIN_OBJECT",
                    info=info,
                    line=line,
                    evidence=target,
                    message=(
                        "Formatter 不得修改 Recommendation/"
                        "Candidate/TradePlan"
                    ),
                )


# ---------------------------------------------------------------------------
# Portfolio/runtime ownership
# ---------------------------------------------------------------------------


def audit_allocator(
    info: ModuleInfo,
    findings: list[Finding],
) -> None:
    if (
        info.module
        != "engine.portfolio.allocator"
        or info.tree is None
    ):
        return

    forbidden_imports = {
        "engine.screeners",
        "engine.scorers",
        "engine.planners",
        "engine.risk_manager",
        "engine.recommendation_engine",
        "engine.evaluators",
    }

    for prefix in forbidden_imports:
        if import_matches(
            info.imports,
            prefix,
        ):
            add_finding(
                findings,
                severity="HIGH",
                code="ALLOCATOR_DEPENDENCY_VIOLATION",
                info=info,
                message=(
                    "PortfolioAllocator 只能消费最终 Recommendation，"
                    f"不得依赖 {prefix}"
                ),
            )

    for call in call_nodes(
        info.tree,
        "RecommendationResult",
    ):
        add_finding(
            findings,
            severity="HIGH",
            code="ALLOCATOR_CREATES_RECOMMENDATION",
            info=info,
            line=getattr(
                call,
                "lineno",
                0,
            ),
            message=(
                "PortfolioAllocator 不得创建/改写 RecommendationResult"
            ),
        )

    legacy = {
        "event_id",
        "risk_reward_ratio",
        "score",
    }

    # Avoid flagging generic local 'score' accidentally.
    #
    # Only detect specific legacy attribute paths.
    legacy_patterns = {
        r"\bcandidate\.event_id\b":
            "candidate.event_id",

        r"\bcandidate\.risk_reward_ratio\b":
            "candidate.risk_reward_ratio",

        r"\bcandidate\.score\b":
            "candidate.score",
    }

    for (
        pattern,
        label,
    ) in legacy_patterns.items():
        match = re.search(
            pattern,
            info.source,
        )

        if match:
            line = (
                info.source[
                    : match.start()
                ].count(
                    "\n"
                )
                + 1
            )

            add_finding(
                findings,
                severity="HIGH",
                code="ALLOCATOR_LEGACY_CANDIDATE",
                info=info,
                line=line,
                symbol=label,
                message=(
                    "PortfolioAllocator 仍读取旧 Candidate contract: "
                    f"{label}"
                ),
            )


def audit_state_store(
    info: ModuleInfo,
    findings: list[Finding],
) -> None:
    if (
        info.module
        != "engine.runtime.state_store"
        or info.tree is None
    ):
        return

    for (
        identifier,
        line,
    ) in find_exact_identifiers(
        info,
        {
            "event_id",
        },
    ):
        add_finding(
            findings,
            severity="HIGH",
            code="STATE_STORE_EVENT_ID_LEGACY",
            info=info,
            line=line,
            symbol=identifier,
            message=(
                "Runtime State Store 必须使用 candidate_id，"
                "不得继续使用 event_id"
            ),
        )


def audit_runner(
    info: ModuleInfo,
    findings: list[Finding],
) -> None:
    if (
        info.module
        != "engine.runtime.runner"
        or info.tree is None
    ):
        return

    required = {
        "engine.recommendation_engine",
        "engine.portfolio.allocator",
        "engine.runtime.state_store",
    }

    for prefix in required:
        if not import_matches(
            info.imports,
            prefix,
        ):
            add_finding(
                findings,
                severity="HIGH",
                code="RUNNER_MISSING_REQUIRED_LAYER",
                info=info,
                message=(
                    "Runtime Runner 缺少统一调用链依赖 "
                    f"{prefix}"
                ),
            )

    forbidden = {
        "engine.screeners",
        "engine.scorers",
        "engine.planners",
        "engine.risk_manager",
    }

    for prefix in forbidden:
        if import_matches(
            info.imports,
            prefix,
        ):
            add_finding(
                findings,
                severity="HIGH",
                code="RUNNER_BYPASSES_ENGINE",
                info=info,
                message=(
                    "Runtime Runner 不得绕过 RecommendationEngine "
                    f"调用 {prefix}"
                ),
            )

    for call in call_nodes(
        info.tree,
        "RecommendationResult",
    ):
        add_finding(
            findings,
            severity="HIGH",
            code="RUNNER_CREATES_RECOMMENDATION",
            info=info,
            line=getattr(
                call,
                "lineno",
                0,
            ),
            message=(
                "Runtime Runner 不得创建新的 RecommendationResult"
            ),
        )

    if re.search(
        r"\bevent_id\b",
        info.source,
    ):
        match = re.search(
            r"\bevent_id\b",
            info.source,
        )

        assert match is not None

        line = (
            info.source[
                : match.start()
            ].count(
                "\n"
            )
            + 1
        )

        add_finding(
            findings,
            severity="HIGH",
            code="RUNNER_EVENT_ID_LEGACY",
            info=info,
            line=line,
            message=(
                "Runtime Runner 必须使用 candidate_id，"
                "不得使用 event_id"
            ),
        )


# ---------------------------------------------------------------------------
# Entrypoint routing
# ---------------------------------------------------------------------------


ENTRYPOINT_RULES = {
    "main": {
        "required": {
            "engine.recommendation_engine",
        },
        "forbidden": {
            "engine.screener",
            "engine.screeners",
            "engine.scorers",
            "engine.planners",
            "engine.risk_manager",
            "agent.brain",
        },
    },
    "web.api": {
        "required": {
            "engine.recommendation_engine",
        },
        "forbidden": {
            "engine.screener",
            "engine.screeners",
            "engine.scorers",
            "engine.planners",
            "engine.risk_manager",
            "agent.brain",
        },
    },
    "scripts.backtest_swing": {
        "required": {
            "engine.recommendation_engine",
            "engine.evaluators.swing",
        },
        "forbidden": {
            "engine.screener",
            "engine.screeners",
            "engine.scorers",
            "engine.planners",
            "engine.risk_manager",
            "agent.brain",
        },
    },
    "scripts.diagnose_swing": {
        "required": {
            "engine.recommendation_engine",
        },
        "forbidden": {
            "engine.screener",
            "engine.screeners",
            "engine.scorers",
            "engine.planners",
            "engine.risk_manager",
            "engine.evaluators",
            "agent.brain",
        },
    },
    "engine.runtime.runner": {
        "required": {
            "engine.recommendation_engine",
            "engine.portfolio.allocator",
        },
        "forbidden": {
            "engine.screener",
            "engine.screeners",
            "engine.scorers",
            "engine.planners",
            "engine.risk_manager",
            "agent.brain",
        },
    },
}


def audit_entrypoint(
    info: ModuleInfo,
    findings: list[Finding],
) -> None:
    rules = (
        ENTRYPOINT_RULES.get(
            info.module
        )
    )

    if (
        rules is None
        or info.tree is None
    ):
        return

    for required in rules[
        "required"
    ]:
        if not import_matches(
            info.imports,
            required,
        ):
            add_finding(
                findings,
                severity="HIGH",
                code="ENTRYPOINT_MISSING_UNIFIED_ENGINE_PATH",
                info=info,
                message=(
                    "Entrypoint 缺少必须依赖: "
                    f"{required}"
                ),
            )

    for forbidden in rules[
        "forbidden"
    ]:
        if import_matches(
            info.imports,
            forbidden,
        ):
            add_finding(
                findings,
                severity="HIGH",
                code="ENTRYPOINT_BYPASSES_RECOMMENDATION_ENGINE",
                info=info,
                message=(
                    "Entrypoint 不得直接依赖策略层: "
                    f"{forbidden}"
                ),
            )

    for call in call_nodes(
        info.tree,
        "RecommendationResult",
    ):
        add_finding(
            findings,
            severity="HIGH",
            code="ENTRYPOINT_CREATES_RECOMMENDATION",
            info=info,
            line=getattr(
                call,
                "lineno",
                0,
            ),
            message=(
                "Entrypoint 不得自行创建 RecommendationResult"
            ),
        )


# ---------------------------------------------------------------------------
# Recommendation authority audit
# ---------------------------------------------------------------------------


def audit_recommendation_constructors(
    modules: dict[
        str,
        ModuleInfo,
    ],
    findings: list[Finding],
) -> None:
    """RecommendationResult production authority.

    Allowed:
        engine.recommendation_engine
        tests

    Schemas define the class but do not construct a public decision.
    """

    allowed_prefixes = (
        "tests.",
        "test_",
        "scripts.test_",
    )

    for info in modules.values():
        if (
            info.tree is None
            or info.module
            == "engine.recommendation_engine"
            or info.module
            == "agent.schemas"
        ):
            continue

        if any(
            info.module.startswith(
                prefix
            )
            for prefix
            in allowed_prefixes
        ):
            continue

        for call in call_nodes(
            info.tree,
            "RecommendationResult",
        ):
            add_finding(
                findings,
                severity="HIGH",
                code="MULTIPLE_RECOMMENDATION_AUTHORITY",
                info=info,
                line=getattr(
                    call,
                    "lineno",
                    0,
                ),
                message=(
                    "只有 RecommendationEngine "
                    "可以创建生产 RecommendationResult"
                ),
            )


# ---------------------------------------------------------------------------
# Schema boundary audit
# ---------------------------------------------------------------------------


def class_fields(
    tree: ast.AST,
    class_name: str,
) -> set[str]:
    for node in ast.walk(
        tree
    ):
        if not isinstance(
            node,
            ast.ClassDef,
        ):
            continue

        if node.name != class_name:
            continue

        fields: set[str] = set()

        for item in node.body:
            if isinstance(
                item,
                ast.AnnAssign,
            ) and isinstance(
                item.target,
                ast.Name,
            ):
                fields.add(
                    item.target.id
                )

        return fields

    return set()


def audit_schema_boundaries(
    info: ModuleInfo,
    findings: list[Finding],
) -> None:
    if (
        info.module
        != "agent.schemas"
        or info.tree is None
    ):
        return

    candidate_fields = (
        class_fields(
            info.tree,
            "SwingCandidate",
        )
    )

    evidence_fields = (
        class_fields(
            info.tree,
            "EvidenceSnapshot",
        )
    )

    trade_plan_fields = (
        class_fields(
            info.tree,
            "TradePlan",
        )
    )

    recommendation_fields = (
        class_fields(
            info.tree,
            "RecommendationResult",
        )
    )

    forbidden_candidate_geometry = {
        "entry_zone",
        "entry_target",
        "stop_loss",
        "take_profit_targets",
        "risk_reward_ratio",
        "gross_rr",
        "net_rr",
        "risk_metrics",
        "position_quantity",
        "leverage",
    }

    for field in sorted(
        candidate_fields
        & forbidden_candidate_geometry
    ):
        add_finding(
            findings,
            severity="HIGH",
            code="SCHEMA_CANDIDATE_OWNS_TRADE_GEOMETRY",
            info=info,
            symbol=field,
            message=(
                "SwingCandidate 不得拥有 TradePlan geometry: "
                f"{field}"
            ),
        )

    forbidden_evidence = {
        "state",
        "action",
        "actionable",
        "risk_reward_ratio",
        "minimum_rr",
        "min_rr",
        "gross_rr",
        "net_rr",
        "entry_zone",
        "stop_loss",
        "take_profit_targets",
    }

    for field in sorted(
        evidence_fields
        & forbidden_evidence
    ):
        add_finding(
            findings,
            severity="HIGH",
            code="SCHEMA_EVIDENCE_OWNS_DECISION",
            info=info,
            symbol=field,
            message=(
                "EvidenceSnapshot 不得拥有决策/交易几何字段: "
                f"{field}"
            ),
        )

    required_plan = {
        "candidate_id",
        "plan",
        "metrics",
        "risk_metrics",
    }

    missing_plan = (
        required_plan
        - trade_plan_fields
    )

    for field in sorted(
        missing_plan
    ):
        add_finding(
            findings,
            severity="HIGH",
            code="SCHEMA_TRADE_PLAN_CONTRACT_MISSING",
            info=info,
            symbol=field,
            message=(
                "TradePlan 缺少新架构字段: "
                f"{field}"
            ),
        )

    required_recommendation = {
        "request",
        "state",
        "action",
        "candidate",
        "plan",
        "reason_codes",
    }

    missing_recommendation = (
        required_recommendation
        - recommendation_fields
    )

    for field in sorted(
        missing_recommendation
    ):
        add_finding(
            findings,
            severity="HIGH",
            code="SCHEMA_RECOMMENDATION_CONTRACT_MISSING",
            info=info,
            symbol=field,
            message=(
                "RecommendationResult 缺少权威 contract 字段: "
                f"{field}"
            ),
        )


# ---------------------------------------------------------------------------
# Parse audit
# ---------------------------------------------------------------------------


def audit_parse_errors(
    modules: dict[
        str,
        ModuleInfo,
    ],
    findings: list[Finding],
) -> None:
    for info in modules.values():
        if not info.parse_error:
            continue

        add_finding(
            findings,
            severity="HIGH",
            code="PYTHON_PARSE_ERROR",
            info=info,
            message=(
                info.parse_error
            ),
        )


# ---------------------------------------------------------------------------
# Audit orchestration
# ---------------------------------------------------------------------------


def audit_module(
    info: ModuleInfo,
    findings: list[Finding],
) -> None:
    if info.tree is None:
        return

    audit_legacy_contracts(
        info,
        findings,
    )

    audit_feature_layer(
        info,
        findings,
    )

    audit_screener_layer(
        info,
        findings,
    )

    audit_scorer_layer(
        info,
        findings,
    )

    audit_planner_layer(
        info,
        findings,
    )

    audit_recommendation_engine(
        info,
        findings,
    )

    audit_evaluator_layer(
        info,
        findings,
    )

    audit_brain(
        info,
        findings,
    )

    audit_formatter(
        info,
        findings,
    )

    audit_allocator(
        info,
        findings,
    )

    audit_state_store(
        info,
        findings,
    )

    audit_runner(
        info,
        findings,
    )

    audit_entrypoint(
        info,
        findings,
    )

    audit_schema_boundaries(
        info,
        findings,
    )


def deduplicate_findings(
    findings: Iterable[Finding],
) -> list[Finding]:
    unique: dict[
        tuple[
            str,
            str,
            str,
            int,
            str,
        ],
        Finding,
    ] = {}

    for finding in findings:
        key = (
            finding.severity,
            finding.code,
            finding.file,
            finding.line,
            finding.symbol,
        )

        unique[
            key
        ] = finding

    return sorted(
        unique.values(),
        key=lambda item: (
            SEVERITY_ORDER.get(
                item.severity,
                99,
            ),
            item.file,
            item.line,
            item.code,
            item.symbol,
        ),
    )


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


OWNERSHIP = {
    "market_facts": (
        'cryptokolagent.analysis.indicators.swing_features'
    ),
    "candidate_lifecycle": (
        'cryptokolagent.strategies.swing.candidate_screener'
    ),
    "evidence": (
        "engine.scorers.swing"
    ),
    "trade_geometry": (
        'cryptokolagent.strategies.swing.trade_planner'
    ),
    "recommendation_state": (
        "engine.recommendation_engine"
    ),
    "portfolio_allocation": (
        "engine.portfolio.allocator"
    ),
    "execution_simulation": (
        'cryptokolagent.strategies.swing.execution_evaluator'
    ),
    "explanation": (
        "agent.brain"
    ),
    "runtime_persistence": (
        "engine.runtime.state_store"
    ),
}


def build_report(
    *,
    root: Path,
    modules: dict[
        str,
        ModuleInfo,
    ],
    findings: list[Finding],
) -> dict:
    severity_counts = {
        severity: sum(
            1
            for finding
            in findings
            if (
                finding.severity
                == severity
            )
        )
        for severity in (
            "HIGH",
            "MEDIUM",
            "LOW",
        )
    }

    return {
        "architecture": (
            "UNIFIED_SWING_RECOMMENDATION_ENGINE"
        ),
        "root": str(
            root
        ),
        "summary": {
            "python_files": len(
                modules
            ),
            "parse_errors": sum(
                1
                for info
                in modules.values()
                if info.parse_error
            ),
            "findings": len(
                findings
            ),
            "severity_counts": (
                severity_counts
            ),
            "passes_high_severity": (
                severity_counts[
                    "HIGH"
                ]
                == 0
            ),
        },
        "ownership": (
            OWNERSHIP
        ),
        "entrypoints": sorted(
            ENTRYPOINT_RULES
        ),
        "findings": [
            asdict(
                finding
            )
            for finding
            in findings
        ],
        "modules": {
            module: {
                "file": (
                    info.relative_path
                ),
                "imports": sorted(
                    info.imports
                ),
                "parse_error": (
                    info.parse_error
                ),
            }
            for (
                module,
                info,
            ) in sorted(
                modules.items()
            )
        },
    }


def print_report(
    report: dict,
) -> None:
    summary = (
        report[
            "summary"
        ]
    )

    counts = (
        summary[
            "severity_counts"
        ]
    )

    print(
        "Swing Architecture Audit"
    )

    print(
        "=" * 72
    )

    print(
        "Architecture: "
        f"{report['architecture']}"
    )

    print(
        "Python files: "
        f"{summary['python_files']}"
    )

    print(
        "Parse errors: "
        f"{summary['parse_errors']}"
    )

    print(
        "Findings: "
        f"{summary['findings']}"
    )

    print(
        "HIGH: "
        f"{counts['HIGH']} | "
        "MEDIUM: "
        f"{counts['MEDIUM']} | "
        "LOW: "
        f"{counts['LOW']}"
    )

    print()

    findings = (
        report[
            "findings"
        ]
    )

    if not findings:
        print(
            "PASS: no architecture violations detected."
        )

        return

    for finding in findings:
        location = (
            finding[
                "file"
            ]
        )

        if finding[
            "line"
        ]:
            location += (
                ":"
                + str(
                    finding[
                        "line"
                    ]
                )
            )

        symbol = (
            (
                f" [{finding['symbol']}]"
            )
            if finding[
                "symbol"
            ]
            else ""
        )

        print(
            f"[{finding['severity']}] "
            f"{finding['code']} "
            f"{location}"
            f"{symbol}"
        )

        print(
            "    "
            f"{finding['message']}"
        )

        if finding[
            "evidence"
        ]:
            print(
                "    evidence: "
                f"{finding['evidence']}"
            )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = (
        argparse.ArgumentParser(
            description=(
                "Audit unified Swing "
                "Recommendation architecture"
            )
        )
    )

    parser.add_argument(
        "--root",
        type=Path,
        default=(
            ROOT_DIR
        ),
        help=(
            "Project root"
        ),
    )

    parser.add_argument(
        "--report",
        type=Path,
        default=(
            DEFAULT_REPORT_PATH
        ),
        help=(
            "JSON report output path"
        ),
    )

    parser.add_argument(
        "--fail-on-medium",
        action="store_true",
        help=(
            "Return non-zero when MEDIUM findings exist"
        ),
    )

    return (
        parser.parse_args()
    )


def main() -> int:
    args = (
        parse_args()
    )

    root = (
        args.root
        .resolve()
    )

    modules = (
        load_modules(
            root
        )
    )

    findings: list[
        Finding
    ] = []

    audit_parse_errors(
        modules,
        findings,
    )

    for info in (
        modules.values()
    ):
        audit_module(
            info,
            findings,
        )

    audit_recommendation_constructors(
        modules,
        findings,
    )

    findings = (
        deduplicate_findings(
            findings
        )
    )

    report = (
        build_report(
            root=root,
            modules=modules,
            findings=findings,
        )
    )

    report_path = (
        args.report
    )

    if not report_path.is_absolute():
        report_path = (
            root
            / report_path
        )

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = (
        report_path.with_suffix(
            report_path.suffix
            + ".tmp"
        )
    )

    temporary.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    temporary.replace(
        report_path
    )

    print_report(
        report
    )

    high_count = (
        report[
            "summary"
        ][
            "severity_counts"
        ][
            "HIGH"
        ]
    )

    medium_count = (
        report[
            "summary"
        ][
            "severity_counts"
        ][
            "MEDIUM"
        ]
    )

    if high_count > 0:
        return 1

    if (
        args.fail_on_medium
        and medium_count > 0
    ):
        return 2

    return 0


if __name__ == "__main__":
    sys.exit(
        main()
    )