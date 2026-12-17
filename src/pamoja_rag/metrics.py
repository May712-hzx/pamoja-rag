"""Evaluation metrics, bootstrap confidence intervals and reliability helpers."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .calibration import expected_calibration_error
from .text import exact_match, token_f1


def per_query_retrieval(records: list[dict]) -> dict[str, np.ndarray]:
    n = len(records)
    out = {"recall@1": np.zeros(n), "recall@5": np.zeros(n), "recall@10": np.zeros(n),
           "mrr@10": np.zeros(n), "ndcg@10": np.zeros(n)}
    for i, rec in enumerate(records):
        golds = set(rec["gold_pids"])
        if not golds:
            continue
        top10 = rec["top10_pids"][:10]
        for k in (1, 5, 10):
            if any(p in golds for p in top10[:k]):
                out[f"recall@{k}"][i] = 1.0
        rr = 0.0
        for rank, pid in enumerate(top10, start=1):
            if pid in golds:
                rr = 1.0 / rank
                break
        out["mrr@10"][i] = rr
        dcg = 0.0
        for rank, pid in enumerate(top10, start=1):
            if pid in golds:
                dcg += 1.0 / np.log2(rank + 1)
        ideal_hits = min(len(golds), 10)
        idcg = sum(1.0 / np.log2(r + 1) for r in range(1, ideal_hits + 1))
        out["ndcg@10"][i] = dcg / idcg if idcg > 0 else 0.0
    return out


def per_query_answers(records: list[dict]) -> dict[str, np.ndarray]:
    n = len(records)
    em = np.full(n, np.nan)
    f1 = np.full(n, np.nan)
    for i, rec in enumerate(records):
        if not rec.get("span_eval", True):
            continue
        golds = rec.get("answers", [])
        if not golds:
            continue
        em[i] = exact_match(rec.get("answer", ""), golds)
        f1[i] = token_f1(rec.get("answer", ""), golds)
    return {"em": em, "f1": f1}


def mean_metric(arr: np.ndarray) -> float:
    arr = np.asarray(arr, dtype=np.float64)
    valid = arr[~np.isnan(arr)]
    return float(valid.mean()) if len(valid) else float("nan")


def aggregate(records: list[dict]) -> dict:
    ret = per_query_retrieval(records)
    ans = per_query_answers(records)
    n = len(records)
    res = {"n": n}
    for k, v in ret.items():
        res[k] = mean_metric(v)
    res["em"] = mean_metric(ans["em"])
    res["f1"] = mean_metric(ans["f1"])
    res["n_answer_eval"] = int((~np.isnan(ans["em"])).sum())
    # answer accuracy among questions whose gold passage is inside the reader passage window
    in_window = [i for i, r in enumerate(records) if r.get("has_gold_in_reader_passages")]
    res["gold_in_reader_window_rate"] = len(in_window) / max(n, 1)
    if in_window:
        f1w = ans["f1"][in_window]
        res["f1_given_gold_in_window"] = mean_metric(f1w)
    else:
        res["f1_given_gold_in_window"] = float("nan")
    return res


def per_qtype_summary(records: list[dict]) -> dict[str, dict]:
    by = defaultdict(list)
    for r in records:
        by[r["qtype"]].append(r)
    out = {}
    for qt, rows in sorted(by.items()):
        out[qt] = aggregate(rows)
    return out


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 2026, alpha: float = 0.05) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(values.mean()), float(lo), float(hi)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 2026) -> dict:
    """Paired bootstrap on per-query metric values (NaN rows dropped in both)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    if len(a) == 0:
        return {"diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_value": float("nan"), "n": 0}
    diff = b - a
    observed = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    p_left = float((boot <= 0).mean())
    p_right = float((boot >= 0).mean())
    p = min(1.0, 2.0 * min(p_left, p_right))
    return {"diff": observed, "ci_low": float(lo), "ci_high": float(hi), "p_value": p, "n": int(len(diff))}


def compare_runs(run_a: list[dict], run_b: list[dict], n_boot: int = 1000, seed: int = 2026) -> dict:
    """Paired comparison of B against A over aligned qids."""
    by_a = {r["qid"]: r for r in run_a}
    by_b = {r["qid"]: r for r in run_b}
    common = [q for q in by_a if q in by_b]
    rec_a = [by_a[q] for q in common]
    rec_b = [by_b[q] for q in common]
    ra, rb = per_query_retrieval(rec_a), per_query_retrieval(rec_b)
    aa, ab = per_query_answers(rec_a), per_query_answers(rec_b)
    out = {}
    for key in ["recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10"]:
        out[key] = paired_bootstrap(ra[key], rb[key], n_boot=n_boot, seed=seed)
    for key in ["em", "f1"]:
        out[key] = paired_bootstrap(aa[key], ab[key], n_boot=n_boot, seed=seed)
    return out


def reliability_binary(probs: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> dict:
    probs = np.asarray(probs, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    ece, bins = expected_calibration_error(probs, correct, n_bins=n_bins)
    brier = float(np.mean((probs - correct) ** 2))
    return {"ece": ece, "brier": brier, "bins": bins, "n": int(len(probs))}


def answer_correct_binary(f1_values: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    f1_values = np.asarray(f1_values, dtype=np.float64)
    valid = ~np.isnan(f1_values)
    return (f1_values[valid] >= threshold).astype(np.float64)
