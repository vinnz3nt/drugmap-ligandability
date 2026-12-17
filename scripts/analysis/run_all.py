"""Run every analysis script in order, writing figures to figures/.

    uv run python scripts/analysis/run_all.py
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = [
    "01_overview.py",
    "02_distributions.py",
    "03_correlation.py",
    "04_compare_probes.py",
]


def main() -> int:
    failures = []
    for name in SCRIPTS:
        print(f"\n{'=' * 70}\n{name}\n{'=' * 70}")
        sys.argv = [name]
        try:
            runpy.run_path(str(HERE / name), run_name="__main__")
        except SystemExit as exc:
            if exc.code:
                failures.append((name, exc))
        except Exception as exc:  # noqa: BLE001
            print(f"[error] {name}: {type(exc).__name__}: {exc}")
            failures.append((name, exc))

    if failures:
        print("\nfailed: " + ", ".join(n for n, _ in failures))
        return 1
    print("\nall scripts finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
