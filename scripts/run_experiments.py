"""Convenience wrapper for `python -m pamoja_rag.cli experiments ...`."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pamoja_rag.cli import main  # noqa: E402

if __name__ == "__main__":
    main(["experiments", *sys.argv[1:]])
