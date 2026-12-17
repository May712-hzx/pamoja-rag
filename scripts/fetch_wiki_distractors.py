"""Fetch ~1000 random English Wikipedia intro passages as open-retrieval distractors.

The repository ships data/raw/wiki/en_random_distractors_1000.json so the exact
processed benchmarks can be rebuilt offline; this script documents how that file
was obtained and can regenerate an equivalent distractor pool.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT_DEFAULT = ROOT / "data" / "raw" / "wiki" / "en_random_distractors_1000.json"
API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "PamojaRAG-course-project/1.0 (academic use)"}


def fetch_batch(n: int = 20) -> list[dict]:
    params = {
        "action": "query", "format": "json", "generator": "random",
        "grnnamespace": 0, "grnlimit": n, "prop": "extracts",
        "explaintext": 1, "exintro": 1, "exlimit": "max", "redirects": 1,
    }
    resp = requests.get(API, params=params, headers=HEADERS, timeout=60)
    resp.raise_for_status()
    pages = resp.json().get("query", {}).get("pages", {})
    out = []
    for page in pages.values():
        title = str(page.get("title", "")).strip()
        text = str(page.get("extract", "")).strip()
        if not title or len(text) < 250:
            continue
        if text.lower().startswith(("may refer to", "this is a list", "this list")):
            continue
        out.append({"title": title, "pageid": str(page.get("pageid", "")),
                    "text": text[:1500], "source": "en.wikipedia.org (random intro extract)"})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--out", default=str(OUT_DEFAULT))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists() and not args.force:
        existing = json.loads(out.read_text(encoding="utf-8"))
        print(f"{out} already exists with {len(existing)} passages (use --force to refetch).")
        return
    seen_ids, seen_texts, items = set(), set(), []
    attempts = 0
    with requests.Session() as sess:
        while len(items) < args.n and attempts < 80:
            attempts += 1
            try:
                batch = fetch_batch(20)
            except Exception as exc:  # network hiccup: small pause and retry
                print(f"[warn] batch failed: {exc}")
                time.sleep(2.0)
                continue
            for it in batch:
                if it["pageid"] in seen_ids or it["text"] in seen_texts:
                    continue
                seen_ids.add(it["pageid"])
                seen_texts.add(it["text"])
                items.append(it)
                if len(items) >= args.n:
                    break
            print(f"  collected {len(items)}/{args.n}")
            time.sleep(0.2)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(items[:args.n], ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {len(items[:args.n])} distractors -> {out}")


if __name__ == "__main__":
    main()
