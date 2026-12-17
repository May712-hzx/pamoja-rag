"""End-to-end PamojaRAG pipeline: calibration, retrieval, path search and reader."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass

import numpy as np

from .calibration import FewShotMetricCalibrator, FusionCalibrator, Whitening
from .config import BENCHMARKS, BENCHMARK_LABELS, SEED, SearchConfig, Settings
from .data import load_benchmark
from .embedder import OnnxEmbedder, l2_normalize
from .graph import PassageGraph
from .reader import SpanReader
from .retrieval import BM25Index, minmax_rows, rrf_from_scores, zscore_rows
from .search import PathSearcher
from .text import content_tokens


def stratified_calibration_indices(rows: list[dict], k: int, seed: int = SEED) -> list[int]:
    """Deterministic qtype-stratified few-shot selection from the calibration split."""
    if k <= 0 or not rows:
        return []
    if k >= len(rows):
        return list(range(len(rows)))
    rng = np.random.default_rng(seed)
    groups: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        groups.setdefault(str(row.get("qtype", "what")), []).append(i)
    keys = sorted(groups)
    for key in keys:
        rng.shuffle(groups[key])
    total = len(rows)
    raw_quota = {key: k * len(groups[key]) / total for key in keys}
    quota = {key: int(np.floor(raw_quota[key])) for key in keys}
    remaining = k - sum(quota.values())
    order = sorted(keys, key=lambda key: (-(raw_quota[key] - quota[key]), key))
    pos = 0
    while remaining > 0 and order:
        key = order[pos % len(order)]
        if quota[key] < len(groups[key]):
            quota[key] += 1
            remaining -= 1
        pos += 1
        if pos > 10000:
            break
    chosen: list[int] = []
    for key in keys:
        chosen.extend(groups[key][:quota[key]])
    # if some stratum was smaller than its quota, fill from unused rows
    if len(chosen) < k:
        used = set(chosen)
        leftovers = [i for i in range(total) if i not in used]
        rng.shuffle(leftovers)
        chosen.extend(leftovers[: k - len(chosen)])
    chosen = sorted(chosen)
    rng.shuffle(chosen)
    return chosen[:k]


@dataclass
class PipelineConfig:
    name: str = "pamoja_full"
    retrieval: str = "calibrated"  # calibrated | hybrid | bm25 | dense
    search_mode: str = "astar+mcts"  # none | astar | mcts | both | astar+mcts
    reader: str = "calibrated"  # heuristic | calibrated
    calibration_k: int = 32
    use_whitening: bool = False
    use_metric: bool = True
    use_fusion: bool = True
    metric_temperature: float = 0.08
    metric_l2: float = 0.08
    fusion_temperature: float = 2.0
    fusion_l2: float = 0.35
    fusion_prior: tuple[float, float, float, float] = (0.10, 0.90, 0.05, 0.20)
    reader_l2: float = 4.0
    reader_clip: float = 4.0
    path_prior_blend: float = 0.50

    def as_dict(self) -> dict:
        d = dict(self.__dict__)
        d["fusion_prior"] = list(self.fusion_prior)
        return d


class BenchmarkData:
    """Corpus, splits and cached zero-shot representations for one benchmark."""

    def __init__(self, name: str, embedder: OnnxEmbedder, settings: Settings, progress: bool = True) -> None:
        if name not in BENCHMARKS:
            raise ValueError(f"Unknown benchmark: {name}")
        self.name = name
        self.label = BENCHMARK_LABELS.get(name, name)
        self.embedder = embedder
        self.settings = settings
        raw = load_benchmark(name)
        self.corpus: list[dict] = raw["corpus"]
        self.cal_rows: list[dict] = raw["calibration"]
        self.test_rows: list[dict] = raw["test"]
        self.pid_to_idx = {r["pid"]: i for i, r in enumerate(self.corpus)}
        self.texts = [r["text"] for r in self.corpus]
        self.bm25 = BM25Index(self.texts)
        self.searcher_helpers = None
        t0 = time.perf_counter()
        self.p_raw = embedder.embed(self.texts, prefix="passage", cache_tag=f"{name}_corpus_v2", progress=progress)
        self.q_cal_raw = embedder.embed([r["question"] for r in self.cal_rows], prefix="query",
                                        cache_tag=f"{name}_cal_v2", progress=progress)
        self.q_test_raw = embedder.embed([r["question"] for r in self.test_rows], prefix="query",
                                         cache_tag=f"{name}_test_v2", progress=progress)
        self.embed_seconds = time.perf_counter() - t0
        self.bm25_cal = self.bm25.score_many([r["question"] for r in self.cal_rows])
        self.bm25_test = self.bm25.score_many([r["question"] for r in self.test_rows])
        self.dense_raw_cal = (self.q_cal_raw @ self.p_raw.T).astype(np.float32)
        self.dense_raw_test = (self.q_test_raw @ self.p_raw.T).astype(np.float32)
        self.whiten = Whitening.fit(self.p_raw, variance_threshold=0.90, eps=1e-2)
        self.p_white = self.whiten.transform(self.p_raw)
        self.q_cal_white = self.whiten.transform(self.q_cal_raw)
        self.q_test_white = self.whiten.transform(self.q_test_raw)
        self.dense_white_cal = (self.q_cal_white @ self.p_white.T).astype(np.float32)
        self.dense_white_test = (self.q_test_white @ self.p_white.T).astype(np.float32)
        t1 = time.perf_counter()
        self.graph = PassageGraph.build(self.corpus, self.p_raw, top_k=8)
        self.graph_seconds = time.perf_counter() - t1
        self.span_embed_cache: dict = {}

    def gold_indices(self, rows: list[dict]) -> list[list[int]]:
        out = []
        for r in rows:
            out.append([self.pid_to_idx[p] for p in r["gold_pids"] if p in self.pid_to_idx])
        return out

    def base_index(self, pid: str) -> int | None:
        return self.pid_to_idx.get(pid)


class BenchmarkPipeline:
    def __init__(self, data: BenchmarkData, config: PipelineConfig, search_config: SearchConfig | None = None) -> None:
        self.data = data
        self.cfg = config
        self.search_config = search_config or SearchConfig(path_prior_blend=config.path_prior_blend)
        self.search_config.path_prior_blend = config.path_prior_blend
        self.searcher = PathSearcher(data.graph, self.search_config, seed=SEED)
        self.metric_cal: FewShotMetricCalibrator | None = None
        self.fusion_cal: FusionCalibrator | None = None
        self.fusion_weights: np.ndarray | None = None
        self.reader: SpanReader | None = None
        self.fit_info: dict = {}
        self._path_cache: dict[str, dict] = {}
        self._scores: dict[str, dict] = {}

    # ---------- calibration & scoring ----------
    def _mine_lists(self, score_matrix: np.ndarray, gold_lists: list[list[int]], n_neg: int = 16) -> list[np.ndarray]:
        lists = []
        for i, golds in enumerate(gold_lists):
            if not golds:
                lists.append(np.zeros(0, dtype=np.int64))
                continue
            order = np.argsort(-score_matrix[i], kind="stable")
            negs = [int(j) for j in order if int(j) not in golds][:n_neg]
            lists.append(np.asarray(golds + negs, dtype=np.int64))
        return lists

    def _dense_channel(self) -> dict[str, np.ndarray]:
        """Returns dense similarity matrices for cal/test after whitening/metric settings."""
        d = self.data
        if self.cfg.use_metric and self.metric_cal is not None:
            return {"cal": self._metric_cal_scores, "test": self._metric_test_scores}
        if self.cfg.use_whitening:
            return {"cal": d.dense_white_cal, "test": d.dense_white_test}
        return {"cal": d.dense_raw_cal, "test": d.dense_raw_test}

    def fit(self) -> dict:
        d, cfg = self.data, self.cfg
        k = min(max(int(cfg.calibration_k), 0), len(d.cal_rows))
        cal_idx = stratified_calibration_indices(d.cal_rows, k)
        k = len(cal_idx)
        cal_rows = [d.cal_rows[i] for i in cal_idx]
        self.k_ = k
        self.cal_indices_ = cal_idx
        fit_start = time.perf_counter()
        cal_gold_lists = d.gold_indices(cal_rows)
        info: dict = {"benchmark": d.name, "config": cfg.as_dict(), "k_used": k,
                      "calibration_qids": [r["qid"] for r in cal_rows],
                      "whitening_dim": d.whiten.keep_dim,
                      "whitening_explained": float(d.whiten.explained_variance_ratio.sum())}
        # 1) few-shot diagonal metric calibration (on raw embeddings by default,
        #    optionally on damped PCA-whitened embeddings)
        self.metric_cal = None
        if cfg.retrieval == "calibrated" and cfg.use_metric and k > 0:
            if cfg.use_whitening:
                q_in, p_in, dense_in_cal = d.q_cal_white, d.p_white, d.dense_white_cal
                q_test_in = d.q_test_white
            else:
                q_in, p_in, dense_in_cal = d.q_cal_raw, d.p_raw, d.dense_raw_cal
                q_test_in = d.q_test_raw
            lists = self._mine_lists(dense_in_cal[cal_idx], cal_gold_lists, n_neg=16)
            self.metric_cal = FewShotMetricCalibrator(
                temperature=cfg.metric_temperature, l2=cfg.metric_l2, bound=1.25, maxiter=120
            ).fit(q_in[cal_idx], p_in, lists)
            qm_cal = self.metric_cal.transform(q_in)
            qm_test = self.metric_cal.transform(q_test_in)
            pm = self.metric_cal.transform(p_in)
            self._metric_cal_scores = (qm_cal @ pm.T).astype(np.float32)
            self._metric_test_scores = (qm_test @ pm.T).astype(np.float32)
            info["metric"] = self.metric_cal.to_dict()
            info["metric_space"] = "whitened" if cfg.use_whitening else "raw"
        # 2) fusion calibration over BM25 and the dense channel
        self.fusion_cal = None
        self.fusion_weights = None
        if cfg.retrieval == "calibrated":
            dense = self._dense_channel()
            if cfg.use_fusion:
                feats_cal = [zscore_rows(d.bm25_cal), zscore_rows(dense["cal"]),
                             rrf_from_scores(d.bm25_cal), rrf_from_scores(dense["cal"])]
                feats_test = [zscore_rows(d.bm25_test), zscore_rows(dense["test"]),
                              rrf_from_scores(d.bm25_test), rrf_from_scores(dense["test"])]
                prior = np.asarray(cfg.fusion_prior, dtype=np.float64)
                if k > 0:
                    # mine hard negatives by dense z-score + BM25 z-score
                    mine = feats_cal[0] + feats_cal[1]
                    lists = self._mine_lists(mine[cal_idx], cal_gold_lists, n_neg=16)
                    self.fusion_cal = FusionCalibrator(
                        temperature=cfg.fusion_temperature, l2=cfg.fusion_l2, maxiter=150
                    ).fit([f[cal_idx] for f in feats_cal], lists, prior,
                          ["bm25_z", "dense_z", "rrf_bm25", "rrf_dense"])
                    self.fusion_weights = self.fusion_cal.weights_.astype(np.float64)
                else:
                    self.fusion_weights = prior
                info["fusion_channels"] = ["bm25_z", "dense_z", "rrf_bm25", "rrf_dense"]
                info["fusion_weights"] = [float(w) for w in self.fusion_weights]
                info["fusion_prior"] = [float(w) for w in prior]
                info["fusion_fitted"] = self.fusion_cal is not None
                s_cal = sum(float(w) * f for w, f in zip(self.fusion_weights, feats_cal))
                s_test = sum(float(w) * f for w, f in zip(self.fusion_weights, feats_test))
                self._scores = {"cal": ("calibrated", s_cal.astype(np.float32)),
                                "test": ("calibrated", s_test.astype(np.float32))}
            else:
                self._scores = {"cal": ("dense", dense["cal"]), "test": ("dense", dense["test"])}
        elif cfg.retrieval == "hybrid":
            s_cal = rrf_from_scores(d.bm25_cal) + rrf_from_scores(d.dense_raw_cal)
            s_test = rrf_from_scores(d.bm25_test) + rrf_from_scores(d.dense_raw_test)
            self._scores = {"cal": ("hybrid", s_cal), "test": ("hybrid", s_test)}
        elif cfg.retrieval == "bm25":
            self._scores = {"cal": ("bm25", d.bm25_cal), "test": ("bm25", d.bm25_test)}
        elif cfg.retrieval == "dense":
            self._scores = {"cal": ("dense", d.dense_raw_cal), "test": ("dense", d.dense_raw_test)}
        else:
            raise ValueError(f"Unknown retrieval mode: {cfg.retrieval}")
        info["fit_calibrators_seconds"] = time.perf_counter() - fit_start
        # 3) reader
        t_reader = time.perf_counter()
        self.reader = SpanReader(d.embedder, d.bm25.idf, d.bm25.default_idf, embed_cache=d.span_embed_cache)
        info["reader"] = {"mode": cfg.reader}
        if cfg.reader == "calibrated" and k > 0:
            examples = []
            path_data = self._prepare_path("cal", cal_rows, base_scores=self._scores["cal"][1][cal_idx])
            for i, row in enumerate(cal_rows):
                base_norm, rerank, prior = path_data["base_norm"][i], path_data["rerank"][i], path_data["prior"][i]
                gold_pid = row["gold_pids"][0]
                gold_idx = d.base_index(gold_pid)
                top_idx = self._top_indices(rerank, self.reader.passage_limit)
                passages = [self._passage_obj(j) for j in top_idx]
                meta = self._passage_meta(top_idx, base_norm, rerank, prior)
                gold_meta = {"base_score_norm": float(base_norm[gold_idx]) if gold_idx is not None else 0.0,
                             "rerank_norm": 0.0,
                             "path_prior": float(prior[gold_idx]) if gold_idx is not None else 0.0}
                examples.append({
                    "question": row["question"], "qtype": row["qtype"],
                    "question_emb": d.q_cal_raw[cal_idx[i]],
                    "passages": passages, "passage_meta": meta,
                    "gold_pid": gold_pid, "gold_pids": list(row["gold_pids"]),
                    "gold_passage": self._passage_obj(gold_idx) if gold_idx is not None else None,
                    "gold_meta": gold_meta,
                    "gold_spans": [sp for sp in row.get("answer_spans", []) if sp.get("start", -1) >= 0],
                    "gold_answers": list(row.get("answers", [])),
                })
            stats = self.reader.fit(examples, l2=cfg.reader_l2, clip=cfg.reader_clip)
            info["reader"].update(stats)
            info["reader"]["feature_weights"] = self.reader.ranker.to_dict() if self.reader.ranker else {}
        info["fit_reader_seconds"] = time.perf_counter() - t_reader
        info["total_fit_seconds"] = time.perf_counter() - fit_start
        self.fit_info = info
        return info

    # ---------- path search & passage prep ----------
    def _prepare_path(self, split: str, rows: list[dict], base_scores: np.ndarray | None = None) -> dict:
        qid_sig = hashlib.md5("|".join(str(r["qid"]) for r in rows).encode("utf-8")).hexdigest()[:10]
        cache_key = f"{split}:{len(rows)}:{qid_sig}"
        if cache_key in self._path_cache:
            return self._path_cache[cache_key]
        if base_scores is None:
            base_scores = self._scores[split][1][:len(rows)]
        base_norm = minmax_rows(base_scores)
        if self.cfg.search_mode == "none":
            rerank = base_norm.copy()
            prior = np.zeros_like(base_norm, dtype=np.float64)
            search_records = [{"mode": "none"} for _ in rows]
            self._path_cache[cache_key] = {"base_norm": base_norm, "rerank": rerank, "prior": prior,
                                           "search_records": search_records}
            return self._path_cache[cache_key]
        n = len(self.data.corpus)
        rerank = np.zeros_like(base_norm, dtype=np.float32)
        prior = np.zeros((len(rows), n), dtype=np.float64)
        records: list[dict] = []
        for i, row in enumerate(rows):
            rel = base_norm[i].astype(np.float64)
            q_tokens = set(content_tokens(row["question"]))
            res = self.searcher.search(rel, q_tokens, mode=self.cfg.search_mode, query_id=row["qid"])
            prior[i] = res["prior"]
            rerank[i] = rel + self.cfg.path_prior_blend * res["prior"]
            top_paths = res["top_paths"][:3]
            rec = {"mode": self.cfg.search_mode, "stats": res["stats"],
                   "n_paths": len(res["paths"]),
                   "top_paths": [(list(p["nodes"]), round(float(p["score"]), 4), p["source"], p["length"], round(p["coverage"], 3))
                                 for p in top_paths]}
            records.append(rec)
        out = {"base_norm": base_norm, "rerank": rerank, "prior": prior, "search_records": records}
        self._path_cache[cache_key] = out
        return out

    def _top_indices(self, scores_row: np.ndarray, k: int) -> list[int]:
        order = np.argsort(-np.asarray(scores_row), kind="stable")[:k]
        return [int(j) for j in order]

    def _passage_obj(self, idx: int) -> dict:
        r = self.data.corpus[idx]
        return {"idx": int(idx), "pid": r["pid"], "title": r.get("title", ""), "text": r["text"]}

    def _passage_meta(self, indices: list[int], base_norm_row: np.ndarray, rerank_row: np.ndarray,
                      prior_row: np.ndarray) -> list[dict]:
        vals = np.asarray([rerank_row[j] for j in indices], dtype=np.float64)
        lo, hi = float(vals.min()), float(vals.max())
        out = []
        for idx, val in zip(indices, vals):
            local = (float(val) - lo) / (hi - lo) if hi - lo > 1e-9 else 1.0
            out.append({"base_score_norm": float(base_norm_row[idx]),
                        "rerank_norm": local,
                        "path_prior": float(prior_row[idx])})
        return out

    # ---------- prediction ----------
    def predict(self, split: str = "test", rows: list[dict] | None = None, limit: int | None = None,
                indices: list[int] | None = None, collect_reader_details: bool = True) -> dict:
        d, cfg = self.data, self.cfg
        if rows is None:
            all_rows = d.test_rows if split == "test" else d.cal_rows
            if indices is None:
                indices = list(range(len(all_rows)))
            if limit is not None:
                indices = indices[:limit]
            rows = [all_rows[i] for i in indices]
        elif indices is None:
            indices = list(range(len(rows)))
        path_data = self._prepare_path(split, rows, base_scores=self._scores[split][1][indices])
        base_norm_all = path_data["base_norm"]
        rerank_all = path_data["rerank"]
        prior_all = path_data["prior"]
        search_records = path_data["search_records"]
        # raw score matrices for full-rank diagnostics
        raw_scores = self._scores[split][1]
        records = []
        t_search_reader = time.perf_counter()
        total_reader_seconds = 0.0
        for i, row in enumerate(rows):
            src_i = int(indices[i])
            q_emb = (d.q_test_raw if split == "test" else d.q_cal_raw)[src_i]
            base_norm, rerank, prior = base_norm_all[i], rerank_all[i], prior_all[i]
            order = np.argsort(-rerank, kind="stable")
            top10 = [int(j) for j in order[:10]]
            gold_set = {d.pid_to_idx[p] for p in row["gold_pids"] if p in d.pid_to_idx}
            gold_rank = -1
            if gold_set:
                for rank, idx in enumerate(order, start=1):
                    if int(idx) in gold_set:
                        gold_rank = rank
                        break
            base_order = np.argsort(-raw_scores[src_i], kind="stable")
            base_gold_rank = -1
            if gold_set:
                for rank, idx in enumerate(base_order, start=1):
                    if int(idx) in gold_set:
                        base_gold_rank = rank
                        break
            reader_idx = self._top_indices(rerank, self.reader.passage_limit)
            passages = [self._passage_obj(j) for j in reader_idx]
            meta = self._passage_meta(reader_idx, base_norm, rerank, prior)
            t0 = time.perf_counter()
            mode = "calibrated" if (cfg.reader == "calibrated" and self.reader is not None and self.reader.ranker is not None) else "heuristic"
            pred = self.reader.predict(row["question"], row["qtype"], q_emb, passages, meta, mode=mode)
            total_reader_seconds += time.perf_counter() - t0
            rec = {
                "qid": row["qid"], "benchmark": self.data.name, "config": cfg.name,
                "question": row["question"], "qtype": row["qtype"],
                "gold_pids": list(row["gold_pids"]), "span_eval": bool(row.get("span_eval", True)),
                "answers": list(row.get("answers", [])),
                "top10_pids": [d.corpus[j]["pid"] for j in top10],
                "gold_rank": gold_rank, "base_gold_rank": base_gold_rank,
                "answer": pred["answer"], "answer_passage_rank": pred["passage_rank"],
                "answer_passage_pid": pred["passage_pid"], "reader_score": pred["score"],
                "reader_mode": mode,
                "reader_top": pred["top_candidates"] if collect_reader_details else [],
                "search": search_records[i] if i < len(search_records) else {},
                "top_passage_pids": [p["pid"] for p in passages],
                "path_priors_top": [round(float(m["path_prior"]), 4) for m in meta],
                "has_gold_in_reader_passages": any(p["pid"] in set(row["gold_pids"]) for p in passages),
            }
            records.append(rec)
        elapsed = time.perf_counter() - t_search_reader
        return {"records": records, "elapsed_seconds": elapsed,
                "avg_reader_ms": 1000.0 * total_reader_seconds / max(len(records), 1),
                "avg_total_ms": 1000.0 * elapsed / max(len(records), 1),
                "config": cfg.as_dict(), "fit_info": self.fit_info}
