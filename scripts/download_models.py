"""Download the CPU-friendly ONNX multilingual-E5-small model used by PamojaRAG.

Model choice matters for reproducibility: model_O4.onnx is batch-composition
invariant (a text gets the same vector in any batch), whereas the INT8 dynamic
quantised export varies slightly with batch companions.
"""

from __future__ import annotations

from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
TARGET_DIR = ROOT / "models" / "multilingual-e5-small"
REPO = "intfloat/multilingual-e5-small"
BASE = f"https://huggingface.co/{REPO}/resolve/main"

FILES = {
    "model_O4.onnx": "onnx/model_O4.onnx",
    "tokenizer.json": "onnx/tokenizer.json",
    "tokenizer_config.json": "onnx/tokenizer_config.json",
    "special_tokens_map.json": "onnx/special_tokens_map.json",
    "sentencepiece.bpe.model": "onnx/sentencepiece.bpe.model",
    "config.json": "config.json",
}


def download_file(url: str, target: Path, force: bool = False) -> None:
    if target.exists() and target.stat().st_size > 1000 and not force:
        print(f"[skip] {target} ({target.stat().st_size / 1e6:.1f} MB)")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"[get ] {url}")
    with requests.get(url, stream=True, timeout=180, headers={"User-Agent": "PamojaRAG/1.0"}) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        tmp = target.with_suffix(target.suffix + ".part")
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if not chunk:
                    continue
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r       {done / 1e6:6.1f}/{total / 1e6:.1f} MB", end="")
        print()
        tmp.replace(target)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args()
    for name, remote in FILES.items():
        download_file(f"{BASE}/{remote}", TARGET_DIR / name, force=args.force)
    print(f"Model ready at: {TARGET_DIR}")


if __name__ == "__main__":
    main()
