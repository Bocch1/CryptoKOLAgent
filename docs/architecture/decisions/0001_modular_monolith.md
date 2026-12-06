# ADR 0001: Modular Monolith

Status: Accepted.

Keep a single Python deployment while separating market data, analysis, strategy, risk, portfolio, execution, and application orchestration. Do not switch active runtime imports during the first migration. The canonical package is `src/cryptokolagent`.
