"""Immutable Strategy A invocation: run its original runtime without patching logic."""
from pathlib import Path
import os
import subprocess
import sys

from cryptokolagent.market_data.frozen_strategy_inputs import FROZEN_SUBDIR, frozen_input_paths

FROZEN_RUNTIME = Path(__file__).resolve().parent / "runtime"

def replay(
    output_path: str | Path, *, data_dir: Path | None = None,
    daily: Path | None = None, hourly: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Re-run frozen Strategy A; output is stored outside the source snapshot."""
    script = FROZEN_RUNTIME / "scripts/backtest.py"
    if daily is None or hourly is None:
        root = data_dir if data_dir is not None else Path(os.environ.get("CKA_DATA_DIR", "data/rawdata"))
        frozen_daily, frozen_hourly = frozen_input_paths(root / FROZEN_SUBDIR)
        daily = daily or frozen_daily
        hourly = hourly or frozen_hourly
    return subprocess.run([sys.executable, str(script), "--daily", str(daily.resolve()),
                           "--hourly", str(hourly.resolve()), "--out", str(Path(output_path).resolve())],
                          cwd=FROZEN_RUNTIME, text=True, capture_output=True, check=False)
