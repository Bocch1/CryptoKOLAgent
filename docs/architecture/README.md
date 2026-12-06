# CryptoKOLAgent Architecture

- Python canonical import namespace: `cryptokolagent` (src layout).
- Asset class, instrument type, and trading style are separate dimensions.
- Strategies are organized by independent trading thesis, not copied for every instrument.
- Market data, analysis and research are separated from risk and execution.
- Agent orchestration cannot change a strategy's price levels or order authorizations.
- Runtime entrypoints remain unchanged until explicit parity tests pass.
