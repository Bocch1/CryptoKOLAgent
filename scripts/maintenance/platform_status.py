"""Read-only operational inventory of the CryptoKOLAgent project.

This report separates verified source presence from production readiness. It
performs no network requests, trades, or market-data writes.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import json
from pathlib import Path


def inspect(root: Path) -> dict:
    root = root.resolve()
    checks = {
        'canonical_package': 'src/cryptokolagent',
        'recommendation_api': 'web/api.py',
        'dashboard': 'web/dashboard.py',
        'dashboard_template': 'web/dashboard.html',
        'frozen_strategy_runner': 'src/cryptokolagent/interfaces/cli/strategy_a_backtest.py',
        'binance_public_provider': 'src/cryptokolagent/market_data/providers/binance_public_legacy.py',
        'binance_archive_provider': 'src/cryptokolagent/market_data/providers/binance_vision_archive.py',
        'binance_offline_tests': 'tests/test_market_data_offline_integration.py',
    }
    inventory = {key: (root / rel).exists() for key, rel in checks.items()}
    candidate_shims = [
        'data/loader.py', 'engine/evaluators/swing.py', 'engine/planners/swing.py',
        'engine/screeners/swing.py', 'market_structure/order_blocks.py',
        'market_structure/price_action.py',
    ]
    shims = {}
    for rel in candidate_shims:
        file = root / rel
        if not file.is_file():
            shims[rel] = 'ABSENT'
            continue
        try:
            source = file.read_text(encoding='utf-8-sig')
            tree = ast.parse(source, filename=rel)
            shims[rel] = 'COMPATIBILITY_SHIM' if ('Compatibility import for ' in source[:350] and
                any(isinstance(node, ast.Assign) and any(
                    isinstance(target, ast.Subscript) for target in node.targets)
                    for node in tree.body)) else 'IMPLEMENTATION_OR_UNCLASSIFIED'
        except (OSError, UnicodeError, SyntaxError):
            shims[rel] = 'UNREADABLE'
    return {
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'project_root': str(root),
        'components': inventory,
        'legacy_paths': shims,
        'status': 'SOURCE_INVENTORY_ONLY',
        'offline_provider_contract': 'RUN_PYTEST_TO_VERIFY',
        'strategy_a_unchanged': 'RUN_FROZEN_REPLAY_TO_VERIFY',
        'real_time_market_feed_verified': False,
        'intraday_and_spot_parity_verified': False,
        'strategy_b_production_approved': False,
        'paper_execution_verified': False,
        'live_execution_enabled': False,
        'public_deployment_security_verified': False,
        'notes': ['Source inventory alone cannot prove runtime, data freshness, or trading safety.'],
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path.cwd())
    options = parser.parse_args()
    print(json.dumps(inspect(options.root), indent=2, ensure_ascii=False))
