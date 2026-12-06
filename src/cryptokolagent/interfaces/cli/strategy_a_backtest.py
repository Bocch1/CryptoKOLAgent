"""Independent frozen paper replay command."""
import argparse
from pathlib import Path
from cryptokolagent.strategies.swing.daily_structure_flip.strategy import replay

def main():
    parser = argparse.ArgumentParser(description="Run the frozen Strategy A paper replay")
    parser.add_argument("--out", type=Path, default=Path("var/reports/daily_structure_flip.json"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = replay(args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="")
    if result.returncode:
        raise SystemExit(result.returncode)

if __name__ == "__main__":
    main()
