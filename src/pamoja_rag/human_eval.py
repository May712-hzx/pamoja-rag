"""Blind human evaluation: sample construction, local annotation UI and aggregation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .config import BENCHMARKS, BENCHMARK_LABELS, RESULTS_DIR, SEED
from .data import read_jsonl, write_jsonl

CHOICES = ("A", "B", "tie", "both_wrong")


def _read_records(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Missing prediction records: {path}. Run the experiments first.")
    return read_jsonl(path)


def build_human_eval_items(results_dir: Path | str = RESULTS_DIR, n_per_benchmark: int = 12,
                           seed: int = SEED, baseline_id: str = "dense",
                           system_id: str = "pamoja_full") -> dict:
    """Samples blind A/B pairs from saved test predictions.

    The items file contains no system identity; the side mapping is stored in key.json.
    """
    results_dir = Path(results_dir)
    eval_dir = results_dir / "human_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    rng = __import__("numpy").random.default_rng(seed)
    items: list[dict] = []
    key: dict[str, dict] = {}
    for benchmark in BENCHMARKS:
        base = {r["qid"]: r for r in _read_records(results_dir / benchmark / f"{baseline_id}_test_records.jsonl")}
        full = {r["qid"]: r for r in _read_records(results_dir / benchmark / f"{system_id}_test_records.jsonl")}
        pool = [qid for qid in sorted(base) if qid in full
                and bool(base[qid].get("span_eval", True)) and bool(full[qid].get("span_eval", True))
                and base[qid].get("answers") and full[qid].get("answers")]
        if not pool:
            continue
        n = min(n_per_benchmark, len(pool))
        chosen = sorted(rng.choice(pool, size=n, replace=False).tolist())
        for i, qid in enumerate(chosen):
            rb, rf = base[qid], full[qid]
            pamoja_is_a = bool(rng.integers(0, 2) == 0)
            item_id = f"{benchmark}-{len(items) + 1:03d}"
            item = {
                "item_id": item_id,
                "benchmark": benchmark,
                "benchmark_label": BENCHMARK_LABELS.get(benchmark, benchmark),
                "question": rf["question"],
                "qtype": rf.get("qtype", ""),
                "reference_answers": list(rf.get("answers", [])),
                "reference_answers_sw": list(rb.get("answers_lang", [])),
                "answer_A": rf["answer"] if pamoja_is_a else rb["answer"],
                "answer_B": rb["answer"] if pamoja_is_a else rf["answer"],
            }
            items.append(item)
            key[item_id] = {
                "benchmark": benchmark,
                "qid": qid,
                "pamoja_side": "A" if pamoja_is_a else "B",
                "pamoja_model": system_id,
                "baseline_model": baseline_id,
                "pamoja_answer": rf["answer"],
                "baseline_answer": rb["answer"],
                "gold_answers": list(rf.get("answers", [])),
            }
    write_jsonl(eval_dir / "items.jsonl", items)
    (eval_dir / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")
    meta = {"n_items": len(items), "seed": seed, "baseline_id": baseline_id,
            "system_id": system_id, "benchmarks": sorted({it["benchmark"] for it in items})}
    (eval_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"items_path": str(eval_dir / "items.jsonl"), "n_items": len(items), **meta}


def _load_annotations(eval_dir: Path) -> dict[str, dict]:
    path = eval_dir / "annotations.jsonl"
    if not path.exists():
        return {}
    latest: dict[str, dict] = {}
    for row in read_jsonl(path):
        if row.get("item_id") and row.get("choice") in CHOICES:
            latest[str(row["item_id"])] = row
    return latest


def summarize_human_eval(results_dir: Path | str = RESULTS_DIR) -> dict:
    eval_dir = Path(results_dir) / "human_eval"
    key_path = eval_dir / "key.json"
    if not key_path.exists():
        return {"n_items": 0, "n_annotations": 0, "status": "items_not_built"}
    key = json.loads(key_path.read_text(encoding="utf-8"))
    annotations = _load_annotations(eval_dir)
    if not annotations:
        return {"n_items": len(key), "n_annotations": 0, "status": "no_annotations"}

    def empty() -> dict:
        return {"n": 0, "pamoja_win": 0, "baseline_win": 0, "tie": 0, "both_wrong": 0}

    by_bench: dict[str, dict] = {b: empty() for b in BENCHMARKS}
    overall = empty()
    for item_id, ann in annotations.items():
        if item_id not in key:
            continue
        info = key[item_id]
        choice = ann["choice"]
        if choice == info["pamoja_side"]:
            outcome = "pamoja_win"
        elif choice in ("A", "B"):
            outcome = "baseline_win"
        else:
            outcome = choice
        b = info["benchmark"]
        for bucket in (by_bench.setdefault(b, empty()), overall):
            bucket["n"] += 1
            bucket[outcome] += 1

    def with_rates(bucket: dict) -> dict:
        n = bucket["n"]
        decided = n - bucket["both_wrong"]
        out = dict(bucket)
        out["win_rate"] = (bucket["pamoja_win"] + 0.5 * bucket["tie"]) / max(decided, 1) if decided else float("nan")
        out["strict_win_rate"] = bucket["pamoja_win"] / max(decided, 1) if decided else float("nan")
        out["tie_rate"] = bucket["tie"] / max(n, 1) if n else float("nan")
        return out

    summary = {
        "n_items": len(key),
        "n_annotations": overall["n"],
        "status": "annotated",
        "overall": with_rates(overall),
        "by_benchmark": {b: with_rates(v) for b, v in by_bench.items() if v["n"] > 0},
        "baseline_model": next(iter(key.values())).get("baseline_model", ""),
        "system_model": next(iter(key.values())).get("pamoja_model", ""),
    }
    (eval_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


_PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PamojaRAG 人工盲评</title>
<style>
body{font-family:"Segoe UI","Microsoft YaHei",sans-serif;max-width:920px;margin:24px auto;padding:0 16px;color:#1f2933;background:#f7f8fa}
.card{background:#fff;border:1px solid #dde2e8;border-radius:10px;padding:18px 22px;margin-bottom:16px;box-shadow:0 1px 2px rgba(0,0,0,.04)}
.meta{color:#52606d;font-size:14px}.q{font-size:19px;font-weight:600;margin:10px 0}
.ans{font-size:17px;padding:10px 12px;background:#f1f5f9;border-radius:6px;margin:6px 0}
.gold{color:#0b6e4f;font-size:15px}.prompt{font-weight:600;margin-top:8px}
button{font-size:16px;padding:10px 16px;margin:6px 8px 0 0;border-radius:8px;border:1px solid #94a3b8;background:#fff;cursor:pointer}
button:hover{background:#eef2f7}button.primary{background:#1d4ed8;color:#fff;border-color:#1d4ed8}
textarea{width:100%;box-sizing:border-box;min-height:64px;margin-top:10px;padding:8px;border-radius:6px;border:1px solid #cbd5e1}
a{color:#1d4ed8;text-decoration:none}.bar{display:flex;justify-content:space-between;align-items:center}
</style></head><body>
<div class="bar"><h2>PamojaRAG 人工盲评</h2><span class="meta">进度 {{ done }} / {{ total }} · <a href="/summary">查看汇总</a></span></div>
{% if item %}
<div class="card">
  <div class="meta">{{ item.benchmark_label }} · {{ item.item_id }} · 题型: {{ item.qtype }}</div>
  <div class="q">{{ item.question }}</div>
  <div class="gold">参考答案：{{ item.reference_answers | join(" / ") }}
  {% if item.reference_answers_sw %}（斯瓦希里语参考：{{ item.reference_answers_sw | join(" / ") }}）{% endif %}</div>
  <div class="ans"><b>系统 A：</b>{{ item.answer_A }}</div>
  <div class="ans"><b>系统 B：</b>{{ item.answer_B }}</div>
  <div class="prompt">在不知道系统身份的前提下，哪一个回答更符合参考答案（或更合理地回答了问题）？</div>
  <form method="post" action="/annotate">
    <input type="hidden" name="item_id" value="{{ item.item_id }}">
    <button name="choice" value="A">A 更好</button>
    <button name="choice" value="B">B 更好</button>
    <button name="choice" value="tie">两者相当（平局）</button>
    <button name="choice" value="both_wrong">两者都错误/无关</button>
    <textarea name="note" placeholder="可选备注（例如：答案部分正确、答非所问等）"></textarea>
    <div style="margin-top:10px"><button class="primary" type="submit">提交并进入下一题</button></div>
  </form>
</div>
{% elif total > 0 %}
<div class="card"><h3>全部 {{ total }} 题已完成，感谢！</h3><p><a href="/summary">查看汇总结果</a></p></div>
{% else %}
<div class="card"><h3>尚未生成评估样本</h3><p>请先运行 <code>python -m pamoja_rag.cli human-eval make</code>。</p></div>
{% endif %}
</body></html>"""


def create_app(results_dir: Path | str = RESULTS_DIR):
    from flask import Flask, redirect, render_template_string, request, url_for

    eval_dir = Path(results_dir) / "human_eval"
    items_path = eval_dir / "items.jsonl"
    ann_path = eval_dir / "annotations.jsonl"
    app = Flask(__name__)

    def load_items() -> list[dict]:
        return read_jsonl(items_path) if items_path.exists() else []

    @app.get("/")
    def index():
        items = load_items()
        done = _load_annotations(eval_dir)
        remaining = [it for it in items if it["item_id"] not in done]
        item = remaining[0] if remaining else None
        return render_template_string(_PAGE, item=item, done=len(done), total=len(items))

    @app.post("/annotate")
    def annotate():
        item_id = request.form.get("item_id", "")
        choice = request.form.get("choice", "")
        if item_id and choice in CHOICES:
            row = {"item_id": item_id, "choice": choice, "note": request.form.get("note", "").strip(),
                   "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            ann_path.parent.mkdir(parents=True, exist_ok=True)
            with ann_path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return redirect(url_for("index"))

    @app.get("/summary")
    def summary():
        data = summarize_human_eval(results_dir)
        return ("<pre style='font-family:Consolas,monospace;white-space:pre-wrap'>"
                + json.dumps(data, ensure_ascii=False, indent=2).replace("<", "&lt;")
                + "</pre><p><a href='/'>返回继续标注</a></p>")

    return app


def serve_human_eval(results_dir: Path | str = RESULTS_DIR, host: str = "127.0.0.1", port: int = 5057) -> None:
    app = create_app(results_dir)
    print(f"Human evaluation UI: http://{host}:{port}/  (Ctrl+C to stop)")
    app.run(host=host, port=port, debug=False)
