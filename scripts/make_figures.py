"""Generate paper figures from results/ into paper/figures/."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pamoja_rag.figures import make_all_figures  # noqa: E402


if __name__ == "__main__":
    for path in make_all_figures():
        print(f"figure -> {path}")
