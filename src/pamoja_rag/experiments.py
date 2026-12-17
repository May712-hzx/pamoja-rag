"""Experiment driver: main comparison, ablations, k-sensitivity and confidence reliability."""

from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .config import BENCHMARKS, SEED, Settings
from .data import read_jsonl, write_jsonl
from .embedder import OnnxEmbedder
from .human_eval import build_human_eval_items
from .metrics import aggregate, compare_runs, per_qtype_summary, reliability_binary
from .calibration import MarginPlattCalibrator
from .pipeline import BenchmarkData, BenchmarkPipeline, PipelineConfig


def _spec(config_id: str, label: str, **kwargs) -> dict:
    cfg = PipelineConfig(name=config_id, **kwargs)
    return {"id": config_id, "label": label, "config": cfg}


MAIN_SPECS: list[dict] = [
    _spec("bm25", "BM25 检索 + 启发式阅读器",
          retrieval="bm25", search_mode="none", reader="heuristic", calibration_k=0),
    _spec("dense", "稠密检索 E5 + 启发式阅读器",
          retrieval="dense", search_mode="none", reader="heuristic", calibration_k=0),
    _spec("hybrid", "混合检索 RRF (BM25+E5) + 启发式阅读器",
          retrieval="hybrid", search_mode="none", reader="heuristic", calibration_k=0),
    _spec("pamoja_zeroshot", "PamojaRAG 零样本 (k=0, 无少样本校准)",
          retrieval="calibrated", search_mode="astar+mcts", reader="heuristic", calibration_k=0),
    _spec("pamoja_no_path", "PamojaRAG 去掉路径搜索",
          retrieval="calibrated", search_mode="none", reader="calibrated", calibration_k=32),
    _spec("pamoja_astar", "PamojaRAG 仅 A* 路径搜索",
          retrieval="calibrated", search_mode="astar", reader="calibrated", calibration_k=32),
    _spec("pamoja_mcts", "PamojaRAG 仅 MCTS 路径搜索",
          retrieval="calibrated", search_mode="mcts", reader="calibrated", calibration_k=32),
    _spec("pamoja_no_fusion", "PamojaRAG 去掉融合校准 (仅度量校准)",
          retrieval="calibrated", search_mode="astar+mcts", reader="calibrated", calibration_k=32,
          use_fusion=False),
    _spec("pamoja_no_metric", "PamojaRAG 去掉度量校准 (仅融合校准)",
          retrieval="calibrated", search_mode="astar+mcts", reader="calibrated", calibration_k=32,
          use_metric=False),
    _spec("pamoja_whitening", "PamojaRAG 使用阻尼白化嵌入",
          retrieval="calibrated", search_mode="astar+mcts", reader="calibrated", calibration_k=32,
          use_whitening=True),
    _spec("pamoja_heuristic_reader", "PamojaRAG 去掉阅读器校准 (启发式阅读器)",
          retrieval="calibrated", search_mode="astar+mcts", reader="heuristic", calibration_k=32),
    _spec("pamoja_full", "PamojaRAG (完整模型)",
          retrieval="calibrated", search_mode="astar+mcts", reader="calibrated", calibration_k=32),
]
SPEC_BY_ID = {s["id"]: s for s in MAIN_SPECS}


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(data), ensure_ascii=False, indent=2), encoding="utf-8")


def _read_json(path: Path, default: dict | None = None) -> dict:
    if not path.exists():
        return {} if default is None else default
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def _path_lock(path: Path):
    """Cross-process lock (atomic mkdir) so concurrent benchmark runs can share JSON outputs."""
    lock_dir = path.with_name(path.name + ".lock")
    lock_dir.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + 30.0
    while True:
        try:
            os.mkdir(lock_dir)
            break
        except FileExistsError:
            if time.time() > deadline:
                break
            time.sleep(0.02)
    try:
        yield
    finally:
        try:
            os.rmdir(lock_dir)
        except OSError:
            pass


def _merge_section(path: Path, section: str, key: str, value) -> None:
    with _path_lock(path):
        data = _read_json(path, {})
        data.setdefault(section, {})[key] = _jsonable(value)
        _write_json(path, data)


def _merge_top(path: Path, key: str, value) -> None:
    with _path_lock(path):
        data = _read_json(path, {})
        data[key] = _jsonable(value)
        _write_json(path, data)


def search_summary(records: list[dict]) -> dict:
    rows = [r for r in records if r.get("search") and r["search"].get("stats")]
    if not rows:
        return {"n_queries": 0}
    n = len(rows)
    out = {"n_queries": n, "avg_n_paths": float(np.mean([r["search"].get("n_paths", 0) for r in rows]))}
    multi, cov, top_scores, path_lens = [], [], [], []
    for r in rows:
        paths = r["search"].get("top_paths") or []
        if not paths:
            continue
        nodes = paths[0][0]
        path_lens.append(len(nodes))
        cov.append(float(paths[0][4]))
        top_scores.append(float(paths[0][1]))
        multi.append(1.0 if any(len(p[0]) > 1 for p in paths) else 0.0)
    if multi:
        out["multihop_top_path_rate"] = float(np.mean(multi))
        out["avg_top_path_length"] = float(np.mean(path_lens))
        out["avg_top_path_coverage"] = float(np.mean(cov))
        out["avg_top_path_score"] = float(np.mean(top_scores))
    astar = [r["search"]["stats"]["astar"] for r in rows if "astar" in r["search"].get("stats", {})]
    if astar:
        out["avg_astar_expansions"] = float(np.mean([a.get("expansions", 0) for a in astar]))
        out["avg_astar_pushes"] = float(np.mean([a.get("pushes", 0) for a in astar]))
    mcts = [r["search"]["stats"]["mcts"] for r in rows if "mcts" in r["search"].get("stats", {})]
    if mcts:
        out["avg_mcts_tree_nodes"] = float(np.mean([m.get("tree_nodes", 0) for m in mcts]))
        out["avg_mcts_root_visits"] = float(np.mean([m.get("root_visits", 0) for m in mcts]))
        out["avg_mcts_simulations"] = float(np.mean([m.get("simulations", 0) for m in mcts]))
    return out


def _entry(benchmark: str, spec: dict, info: dict, res: dict) -> dict:
    records = res["records"]
    return {
        "benchmark": benchmark,
        "config_id": spec["id"],
        "label": spec["label"],
        "config": spec["config"].as_dict(),
        "metrics": aggregate(records),
        "qtypes": per_qtype_summary(records),
        "search": search_summary(records),
        "latency": {
            "avg_reader_ms": res["avg_reader_ms"],
            "avg_total_ms": res["avg_total_ms"],
            "fit_seconds": info.get("total_fit_seconds"),
            "fit_calibrators_seconds": info.get("fit_calibrators_seconds"),
            "fit_reader_seconds": info.get("fit_reader_seconds"),
        },
        "fit_summary": {
            "k_used": info.get("k_used"),
            "whitening_dim": info.get("whitening_dim"),
            "fusion_weights": info.get("fusion_weights"),
            "fusion_fitted": info.get("fusion_fitted"),
            "metric": info.get("metric", {}),
            "reader": {kk: vv for kk, vv in info.get("reader", {}).items() if kk != "feature_weights"},
        },
    }


def run_main(benchmark: str, settings: Settings | None = None, embedder: OnnxEmbedder | None = None,
             data: BenchmarkData | None = None, force: bool = False,
             config_ids: list[str] | None = None, verbose: bool = True) -> dict:
    settings = settings or Settings()
    results_dir = Path(settings.results_dir)
    main_path = results_dir / "main_results.json"
    all_res = _read_json(main_path, {"benchmarks": {}})
    bench_res = all_res["benchmarks"].setdefault(benchmark, {})
    t0 = time.perf_counter()
    if data is None:
        embedder = embedder or OnnxEmbedder.from_settings(settings)
        if verbose:
            print(f"[{benchmark}] loading benchmark data ...")
        data = BenchmarkData(benchmark, embedder, settings, progress=False)
    specs = [SPEC_BY_ID[i] for i in config_ids] if config_ids else MAIN_SPECS
    for spec in specs:
        cid = spec["id"]
        rec_path = results_dir / benchmark / f"{cid}_test_records.jsonl"
        if not force and cid in bench_res and rec_path.exists():
            if verbose:
                print(f"[{benchmark}] {cid}: cached, skipping")
            continue
        if verbose:
            print(f"[{benchmark}] {cid}: fitting ...", flush=True)
        pipe = BenchmarkPipeline(data, spec["config"])
        info = pipe.fit()
        res = pipe.predict("test")
        write_jsonl(rec_path, res["records"])
        _write_json(results_dir / benchmark / f"{cid}_fit_info.json", info)
        entry = _entry(benchmark, spec, info, res)
        bench_res[cid] = entry
        _merge_section(main_path, "benchmarks", benchmark, bench_res)
        m = entry["metrics"]
        if verbose:
            print(f"[{benchmark}] {cid}: fit {info.get('total_fit_seconds', 0):.1f}s | "
                  f"R@1 {m['recall@1']:.3f} R@5 {m['recall@5']:.3f} MRR {m['mrr@10']:.3f} "
                  f"NDCG {m['ndcg@10']:.3f} EM {m['em']:.3f} F1 {m['f1']:.3f} "
                  f"| {res['avg_total_ms']:.0f} ms/q", flush=True)
    meta_entry = {
        "corpus_total": len(data.corpus),
        "calibration_questions": len(data.cal_rows),
        "test_questions": len(data.test_rows),
        "embed_seconds": data.embed_seconds,
        "graph_seconds": data.graph_seconds,
        "whitening_dim": data.whiten.keep_dim,
        "whitening_explained": float(data.whiten.explained_variance_ratio.sum()),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    _merge_section(main_path, "meta", benchmark, meta_entry)
    save_comparisons(benchmark, results_dir)
    return bench_res


def save_comparisons(benchmark: str, results_dir: Path | str) -> dict:
    results_dir = Path(results_dir)
    full_path = results_dir / benchmark / "pamoja_full_test_records.jsonl"
    if not full_path.exists():
        return {}
    comp_path = results_dir / "comparisons.json"
    all_comp = _read_json(comp_path, {})
    bench_comp = all_comp.setdefault(benchmark, {})
    full = read_jsonl(full_path)
    for spec in MAIN_SPECS:
        cid = spec["id"]
        if cid == "pamoja_full":
            continue
        path = results_dir / benchmark / f"{cid}_test_records.jsonl"
        if not path.exists():
            continue
        bench_comp[cid] = compare_runs(read_jsonl(path), full)
    _merge_top(comp_path, benchmark, bench_comp)
    return bench_comp


def run_k_sensitivity(benchmark: str, settings: Settings | None = None, embedder: OnnxEmbedder | None = None,
                      data: BenchmarkData | None = None, k_values: list[int] | None = None,
                      force: bool = False, verbose: bool = True) -> dict:
    settings = settings or Settings()
    results_dir = Path(settings.results_dir)
    path = results_dir / "k_sensitivity.json"
    all_res = _read_json(path, {})
    bench_res = all_res.setdefault(benchmark, {})
    if data is None:
        embedder = embedder or OnnxEmbedder.from_settings(settings)
        data = BenchmarkData(benchmark, embedder, settings, progress=False)
    if k_values is None:
        k_values = [0, 8, 16, 32, 64]
        if len(data.cal_rows) >= 128:
            k_values.append(128)
    for k in k_values:
        key = str(k)
        if not force and key in bench_res:
            if verbose:
                print(f"[{benchmark}] k={k}: cached, skipping")
            continue
        cfg = PipelineConfig(name=f"pamoja_full_k{k}", retrieval="calibrated", search_mode="astar+mcts",
                             reader="calibrated", calibration_k=k)
        pipe = BenchmarkPipeline(data, cfg)
        if verbose:
            print(f"[{benchmark}] k={k}: fitting ...", flush=True)
        info = pipe.fit()
        res = pipe.predict("test", collect_reader_details=False)
        records = res["records"]
        entry = {
            "k": k, "metrics": aggregate(records), "search": search_summary(records),
            "latency": {"avg_reader_ms": res["avg_reader_ms"], "avg_total_ms": res["avg_total_ms"],
                        "fit_seconds": info.get("total_fit_seconds"),
                        "fit_reader_seconds": info.get("fit_reader_seconds")},
            "fusion_weights": info.get("fusion_weights"),
            "reader_used_examples": info.get("reader", {}).get("n_used_examples"),
        }
        bench_res[key] = entry
        _merge_top(path, benchmark, bench_res)
        m = entry["metrics"]
        if verbose:
            print(f"[{benchmark}] k={k}: fit {info.get('total_fit_seconds', 0):.1f}s | "
                  f"MRR {m['mrr@10']:.3f} NDCG {m['ndcg@10']:.3f} F1 {m['f1']:.3f} EM {m['em']:.3f}", flush=True)
    return bench_res


def reader_margin_features(records: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Extracts [top1, top2, margin] features for rows with reader candidates."""
    rows, mask = [], []
    for r in records:
        top = r.get("reader_top") or []
        if len(top) >= 2:
            s1, s2 = float(top[0]["score"]), float(top[1]["score"])
        elif len(top) == 1:
            s1, s2 = float(top[0]["score"]), float(top[0]["score"]) - 1.0
        else:
            rows.append([0.0, 0.0, 0.0])
            mask.append(False)
            continue
        rows.append([s1, s2, s1 - s2])
        mask.append(True)
    return np.asarray(rows, dtype=np.float64), np.asarray(mask, dtype=bool)


def _valid_answer_rows(records: list[dict]) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Returns F1 and binary-correct vectors over records; NaN marks non-evaluable rows."""
    from .metrics import per_query_answers

    f1 = per_query_answers(records)["f1"]
    valid = ~np.isnan(f1)
    binary = np.where(valid, (f1 >= 0.5).astype(np.float64), np.nan)
    idx = [int(i) for i in np.where(valid)[0]]
    return f1, binary, idx


def run_reliability(benchmark: str, settings: Settings | None = None, embedder: OnnxEmbedder | None = None,
                    data: BenchmarkData | None = None, sample_holdout: int = 120,
                    force: bool = False, verbose: bool = True) -> dict:
    """Fits answer-confidence Platt scaling on held-out calibration rows and evaluates on test."""
    settings = settings or Settings()
    results_dir = Path(settings.results_dir)
    path = results_dir / "reliability.json"
    all_res = _read_json(path, {})
    full_rec_path = results_dir / benchmark / "pamoja_full_test_records.jsonl"
    if not full_rec_path.exists():
        raise FileNotFoundError(f"Run main experiments first: {full_rec_path} missing")
    if not force and benchmark in all_res:
        return all_res[benchmark]
    if data is None:
        embedder = embedder or OnnxEmbedder.from_settings(settings)
        data = BenchmarkData(benchmark, embedder, settings, progress=False)
    cfg = PipelineConfig(name="pamoja_full", retrieval="calibrated", search_mode="astar+mcts",
                         reader="calibrated", calibration_k=32)
    pipe = BenchmarkPipeline(data, cfg)
    info = pipe.fit()
    sel = set(pipe.cal_indices_)
    remaining = [i for i in range(len(data.cal_rows)) if i not in sel]
    rng = np.random.default_rng(SEED + 7)
    holdout = sorted(rng.choice(remaining, size=min(sample_holdout, len(remaining)), replace=False).tolist()) \
        if remaining else []
    hold_records = pipe.predict("cal", indices=holdout)["records"] if holdout else []
    f1_h, bin_h, idx_h = _valid_answer_rows(hold_records)
    feats_h, mask_h = reader_margin_features(hold_records)
    use_h = [i for i in idx_h if mask_h[i]]
    test_records = read_jsonl(full_rec_path)
    f1_t, bin_t, idx_t = _valid_answer_rows(test_records)
    feats_t, mask_t = reader_margin_features(test_records)
    use_t = [i for i in idx_t if mask_t[i]]

    def naive_probs(feats: np.ndarray) -> np.ndarray:
        margin = np.clip(feats[:, 2], -30, 30)
        return 1.0 / (1.0 + np.exp(-margin))

    out = {
        "benchmark": benchmark, "holdout_n": len(hold_records),
        "holdout_valid_n": len(use_h), "holdout_correct_n": int(bin_h[idx_h].sum()) if idx_h else 0,
        "test_valid_n": len(use_t), "test_correct_n": int(bin_t[idx_t].sum()) if idx_t else 0,
        "test_accuracy_f1_0.5": float(bin_t[idx_t].mean()) if idx_t else float("nan"),
    }
    naive_t = reliability_binary(naive_probs(feats_t[use_t]), bin_t[use_t]) if use_t else {}
    out["naive_sigmoid_margin"] = {k: v for k, v in naive_t.items() if k != "bins"}
    out["bins_naive"] = naive_t.get("bins", [])
    if len(use_h) >= 4 and 0 < float(bin_h[idx_h].sum()) < len(use_h):
        platt = MarginPlattCalibrator(l2=0.5).fit(feats_h[use_h], bin_h[[i for i in use_h]])
        probs_t = platt.predict_proba(feats_t[use_t])
        rel = reliability_binary(probs_t, bin_t[use_t]) if use_t else {}
        out["platt"] = {"ece": rel.get("ece"), "brier": rel.get("brier"), "n": rel.get("n")}
        out["bins_platt"] = rel.get("bins", [])
        out["platt_params"] = {"coef": [float(c) for c in platt.coef_], "bias": float(platt.bias_),
                               "mean": [float(m) for m in platt.mean_], "std": [float(s) for s in platt.std_]}
        out["status"] = "platt_fitted"
    else:
        out["platt"] = {"ece": float("nan"), "brier": float("nan"), "n": len(use_t)}
        out["bins_platt"] = []
        out["status"] = "insufficient_holdout_labels"
    out["fit_seconds"] = info.get("total_fit_seconds")
    all_res[benchmark] = out
    _merge_top(path, benchmark, out)
    if verbose:
        print(f"[{benchmark}] reliability holdout {len(use_h)} test {len(use_t)} status={out['status']} "
              f"platt ECE={out['platt'].get('ece')} Brier={out['platt'].get('brier')} "
              f"naive ECE={out['naive_sigmoid_margin'].get('ece')}", flush=True)
    return out


def run_all(benchmark: str, settings: Settings | None = None, suites: tuple[str, ...] = ("main", "k", "reliability"),
            force: bool = False, verbose: bool = True) -> dict:
    settings = settings or Settings()
    embedder = OnnxEmbedder.from_settings(settings)
    data = BenchmarkData(benchmark, embedder, settings, progress=verbose)
    out = {}
    if "main" in suites:
        out["main"] = run_main(benchmark, settings, embedder, data, force=force, verbose=verbose)
    if "k" in suites:
        out["k"] = run_k_sensitivity(benchmark, settings, embedder, data, force=force, verbose=verbose)
    if "reliability" in suites:
        out["reliability"] = run_reliability(benchmark, settings, embedder, data, force=force, verbose=verbose)
    return out


def run_all_human_eval(settings: Settings | None = None, n_per_benchmark: int = 12) -> dict:
    settings = settings or Settings()
    return build_human_eval_items(settings.results_dir, n_per_benchmark=n_per_benchmark)
