"""Unit tests for PamojaRAG core components (no model download required)."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pamoja_rag.calibration import (FewShotMetricCalibrator, FusionCalibrator, ListwiseRanker,
                                    MarginPlattCalibrator, Whitening, expected_calibration_error)
from pamoja_rag.config import SEED, SearchConfig
from pamoja_rag.data import load_benchmark, load_stats, read_jsonl
from pamoja_rag.graph import PassageGraph
from pamoja_rag.human_eval import build_human_eval_items, summarize_human_eval
from pamoja_rag.metrics import (aggregate, bootstrap_ci, compare_runs, answer_correct_binary, per_query_answers,
                                per_query_retrieval)
from pamoja_rag.pipeline import stratified_calibration_indices
from pamoja_rag.reader import FEATURE_NAMES, SpanReader, SpanCandidate
from pamoja_rag.retrieval import BM25Index, minmax_rows, rrf_from_scores, zscore_rows
from pamoja_rag.search import PathSearcher
from pamoja_rag.text import exact_match, normalize_answer, split_sentences, token_f1, tokenize


class DummyEmbedder:
    dim = 384

    def embed(self, texts, prefix="passage", use_cache=False, cache_tag=None, progress=False):
        rows = []
        for t in texts:
            seed = int(hashlib.md5((prefix + "|" + t).encode("utf-8")).hexdigest()[:8], 16)
            vec = np.random.default_rng(seed).normal(size=self.dim).astype(np.float32)
            rows.append(vec / max(float(np.linalg.norm(vec)), 1e-9))
        return np.stack(rows) if rows else np.zeros((0, self.dim), dtype=np.float32)


class TestTextMetrics(unittest.TestCase):
    def test_text_helpers(self):
        self.assertEqual(exact_match("Leipzig", ["leipzig"]), 1.0)
        self.assertAlmostEqual(token_f1("kilometa 106,200", ["106,200"]), 0.8, places=6)
        self.assertEqual(normalize_answer("  Mwaka 1954! "), "mwaka 1954")
        self.assertEqual(tokenize("Dar es Salaam, 1961"), ["dar", "es", "salaam", "1961"])
        sents = split_sentences("Sentensi moja. Sentensi mbili!")
        self.assertGreaterEqual(len(sents), 2)

    def test_retrieval_and_answer_metrics(self):
        records = [
            {"qid": "q1", "gold_pids": ["a"], "top10_pids": ["a", "b"], "answers": ["x"], "answer": "x",
             "qtype": "what", "has_gold_in_reader_passages": True},
            {"qid": "q2", "gold_pids": ["c"], "top10_pids": ["b", "a"], "answers": ["y"], "answer": "z",
             "qtype": "when", "has_gold_in_reader_passages": False},
            {"qid": "q3", "gold_pids": ["d"], "top10_pids": ["b", "c", "d"], "answers": ["w"], "answer": "",
             "qtype": "what", "span_eval": False, "has_gold_in_reader_passages": False},
        ]
        ret = per_query_retrieval(records)
        self.assertEqual(ret["recall@1"].tolist(), [1.0, 0.0, 0.0])
        self.assertEqual(ret["recall@10"].tolist(), [1.0, 0.0, 1.0])
        self.assertAlmostEqual(ret["mrr@10"][2], 1 / 3, places=6)
        ans = per_query_answers(records)
        self.assertAlmostEqual(ans["em"][0], 1.0)
        self.assertTrue(np.isnan(ans["em"][2]))
        agg = aggregate(records)
        self.assertEqual(agg["n_answer_eval"], 2)
        self.assertAlmostEqual(agg["em"], 0.5)
        self.assertAlmostEqual(agg["gold_in_reader_window_rate"], 1 / 3)
        self.assertTrue(np.isfinite(bootstrap_ci(ret["recall@1"])[0]))
        cmp = compare_runs(records[:2], records[:2])
        self.assertEqual(cmp["ndcg@10"]["n"], 2)
        self.assertEqual(cmp["ndcg@10"]["diff"], 0.0)
        self.assertEqual(answer_correct_binary(np.array([0.0, 0.6, np.nan])).tolist(), [0.0, 1.0])

    def test_ece(self):
        ece, bins = expected_calibration_error(np.array([0.9, 0.9, 0.1, 0.1]), np.array([1, 1, 0, 0]), n_bins=5)
        self.assertGreater(ece, 0.0)
        self.assertEqual(len(bins), 5)
        self.assertEqual(sum(b["n"] for b in bins), 4)


class TestRetrievalCalibration(unittest.TestCase):
    def test_bm25_and_fusion_helpers(self):
        docs = ["paka anakimbia nyumbani", "mbwa anakula mfupa", "paka na mbwa wanacheza"]
        idx = BM25Index(docs)
        scores = idx.score("paka")
        self.assertEqual(int(np.argmax(scores)), 0)
        z = zscore_rows(np.array([[1.0, 2.0, 3.0]]))
        self.assertAlmostEqual(float(z.mean()), 0.0, places=5)
        self.assertEqual(minmax_rows(np.array([[1.0, 2.0, 3.0]])).tolist(), [[0.0, 0.5, 1.0]])
        rrf = rrf_from_scores(np.array([3.0, 2.0, 1.0]))
        self.assertEqual(int(np.argmax(rrf)), 0)
        self.assertAlmostEqual(float(rrf[0]), 1 / 61, places=6)

    def test_calibrators(self):
        rng = np.random.default_rng(0)
        p = rng.normal(size=(60, 12)).astype(np.float64)
        p /= np.linalg.norm(p, axis=1, keepdims=True)
        w_true = np.linspace(0.5, 1.5, 12)
        q = p[:6] * w_true[None, :]
        q += 0.05 * rng.normal(size=q.shape)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        lists = [np.array([i, (i + 1) % 60, (i + 7) % 60, (i + 13) % 60]) for i in range(6)]
        cal = FewShotMetricCalibrator(maxiter=40).fit(q, p, lists)
        self.assertEqual(cal.weights_.shape, (12,))
        self.assertLessEqual(cal.final_loss_, cal.initial_loss_)

        wh = Whitening.fit(p, variance_threshold=0.95)
        z = wh.transform(p)
        self.assertEqual(z.shape[0], 60)
        self.assertAlmostEqual(float(np.linalg.norm(z[0])), 1.0, places=5)

        feats = [rng.normal(size=(6, 8)) for _ in range(2)]
        fusion_lists = [np.array([i, (i + 1) % 8, (i + 3) % 8, (i + 5) % 8]) for i in range(6)]
        fc = FusionCalibrator(maxiter=30).fit(feats, fusion_lists, np.array([0.2, 0.8]), ["a", "b"])
        self.assertEqual(fc.combine(feats).shape, (6, 8))
        self.assertTrue(np.all(fc.weights_ >= 0.0))

        flists = [rng.normal(size=(10, 4)) for _ in range(5)]
        pos = [[0], [1], [2], [0], [3]]
        ranker = ListwiseRanker(l2=0.5, maxiter=30).fit(flists, pos, ["f0", "f1", "f2", "f3"])
        self.assertEqual(ranker.score(flists[0]).shape, (10,))
        self.assertTrue(np.all((ranker.predict_proba(flists[0]) >= 0) & (ranker.predict_proba(flists[0]) <= 1)))

        platt = MarginPlattCalibrator().fit(np.array([[1.0, 0.5, 0.5], [0.2, 0.3, -0.1], [0.9, 0.1, 0.8], [0.1, 0.2, -0.1]]),
                                           np.array([1, 0, 1, 0]))
        probs = platt.predict_proba(np.array([[0.8, 0.2, 0.6], [0.2, 0.3, -0.1]]))
        self.assertTrue(np.all((probs > 0) & (probs < 1)))
        self.assertGreater(probs[0], probs[1])


class TestDataAndSelection(unittest.TestCase):
    def test_processed_data_integrity(self):
        stats = load_stats()
        self.assertEqual(set(stats), {"tydi_sw", "afriqa_sw"})
        for name in ("tydi_sw", "afriqa_sw"):
            d = load_benchmark(name)
            pids = {p["pid"] for p in d["corpus"]}
            qids = {r["qid"] for r in d["test"]}
            self.assertEqual(len(qids), len(d["test"]))
            for row in d["test"] + d["calibration"]:
                self.assertTrue(set(row["gold_pids"]) <= pids)
            self.assertEqual(stats[name]["calibration_test_title_overlap"], 0)
            self.assertEqual(stats[name]["calibration_test_passage_overlap"], 0)

    def test_stratified_selection(self):
        rows = [{"qtype": qt} for qt in ["what"] * 50 + ["when"] * 25 + ["who"] * 15 + ["where"] * 10]
        idx = stratified_calibration_indices(rows, 32, seed=SEED)
        self.assertEqual(len(idx), 32)
        self.assertEqual(len(set(idx)), 32)
        self.assertEqual(idx, stratified_calibration_indices(rows, 32, seed=SEED))
        counts = {}
        for i in idx:
            counts[rows[i]["qtype"]] = counts.get(rows[i]["qtype"], 0) + 1
        self.assertEqual(counts, {"what": 16, "when": 8, "who": 5, "where": 3})
        self.assertEqual(len(stratified_calibration_indices(rows, len(rows))), len(rows))


class TestGraphSearch(unittest.TestCase):
    def test_graph_and_path_search(self):
        rng = np.random.default_rng(1)
        corpus = [
            {"pid": "p0", "title": "Mji wa Dar es Salaam", "text": "Dar es Salaam ni mji mkubwa nchini Tanzania."},
            {"pid": "p1", "title": "Tanzania", "text": "Tanzania ina miji mikubwa kama Dar es Salaam na Mwanza."},
            {"pid": "p2", "title": "Mwanza", "text": "Mwanza iko kwenye ziwa Victoria."},
            {"pid": "p3", "title": "Ziwa Victoria", "text": "Ziwa Victoria ni ziwa kubwa barani Afrika."},
            {"pid": "p4", "title": "Kenya", "text": "Kenya ina jiji la Nairobi."},
            {"pid": "p5", "title": "Nairobi", "text": "Nairobi ni mji mkuu wa Kenya."},
        ]
        emb = rng.normal(size=(len(corpus), 16)).astype(np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        graph = PassageGraph.build(corpus, emb, top_k=3)
        self.assertEqual(len(graph), len(corpus))
        self.assertTrue(all(len(n) == 3 for n in graph.neighbors))
        cfg = SearchConfig(anchors=2, max_depth=3, astar_expansions=20, mcts_simulations=12)
        searcher = PathSearcher(graph, cfg, seed=SEED)
        rel = np.array([0.9, 0.7, 0.4, 0.3, 0.1, 0.05])
        r1 = searcher.search(rel, {"mji", "mkuu"}, mode="astar+mcts", query_id="q1")
        r2 = searcher.search(rel, {"mji", "mkuu"}, mode="astar+mcts", query_id="q1")
        self.assertIn("astar", r1["stats"])
        self.assertIn("mcts", r1["stats"])
        self.assertGreater(len(r1["paths"]), 0)
        self.assertEqual(r1["prior"].shape, (len(corpus),))
        self.assertTrue(np.all(r1["prior"] >= 0.0))
        self.assertAlmostEqual(float(r1["prior"][0]), 1.0, places=5)
        self.assertEqual(r1["top_paths"][0]["nodes"], r2["top_paths"][0]["nodes"])
        only_a = searcher.search(rel, {"mji"}, mode="astar", query_id="q1")
        self.assertNotIn("mcts", only_a["stats"])
        only_m = searcher.search(rel, {"mji"}, mode="mcts", query_id="q1")
        self.assertNotIn("astar", only_m["stats"])


class TestReader(unittest.TestCase):
    def test_candidates_features_and_forced_gold(self):
        emb = DummyEmbedder()
        reader = SpanReader(emb, idf_table={}, idf_default=1.0)
        text = "Aleen Bailey (alizaliwa 25 Novemba 1980) ni mwanariadha. Alishiriki Olimpiki ya 2004."
        cands = reader._generate(text, 0, "p0", 0)
        self.assertTrue(any(c.text == "1980" for c in cands))
        sents = split_sentences(text)
        self.assertGreaterEqual(len(sents), 2)
        q_emb = emb.embed(["Aleen Bailey alizaliwa mwaka gani?"], prefix="query")[0]
        meta = [{"base_score_norm": 1.0, "rerank_norm": 1.0, "path_prior": 0.8}]
        feats = reader._featurize(cands[:10], "Aleen Bailey alizaliwa mwaka gani?", "when", q_emb, meta)
        self.assertEqual(feats.shape, (10, len(FEATURE_NAMES)))
        self.assertEqual(len(reader.heuristic_scores(feats)), 10)
        neutral = reader._featurize(cands[:10], "Aleen Bailey alizaliwa mwaka gani?", "when", q_emb, meta,
                                    neutral_context=True)
        for col in ("passage_score_norm", "passage_rank_prior", "path_prior", "passage_rerank_norm"):
            self.assertTrue(np.allclose(neutral[:, FEATURE_NAMES.index(col)], 0.0))
        forced = reader._forced_gold_candidates(
            {"idx": 1, "pid": "p0", "title": "", "text": text}, text, "p0", 0,
            [{"start": text.index("1980"), "end": text.index("1980") + 4, "aligned": True}], ["1980"])
        self.assertEqual(forced[0].text, "1980")
        self.assertEqual(forced[0].phase, "forced_gold")
        tmpl = [SpanCandidate(text="Aleen Bailey", start=0, end=12, passage_idx=1, passage_pid="p0",
                              passage_rank=0, sentence_idx=0, sentence_text=text, n_sentences=2, n_words=2)]
        pos = reader._match_gold(tmpl, {"p0"}, [{"start": 0, "end": 12, "aligned": True}], ["Aleen Bailey"])
        self.assertEqual(pos, {0})


class TestHumanEval(unittest.TestCase):
    def test_blind_items_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for bench in ("tydi_sw", "afriqa_sw"):
                (root / bench).mkdir()
                base_rows, full_rows = [], []
                for i in range(4):
                    qid = f"{bench}-q{i}"
                    base_rows.append({"qid": qid, "question": f"q{i}", "qtype": "what", "span_eval": True,
                                      "answers": ["gold"], "answer": f"bad{i}"})
                    full_rows.append({"qid": qid, "question": f"q{i}", "qtype": "what", "span_eval": True,
                                      "answers": ["gold"], "answer": f"good{i}", "answers_lang": []})
                for cid, rows in (("dense", base_rows), ("pamoja_full", full_rows)):
                    with (root / bench / f"{cid}_test_records.jsonl").open("w", encoding="utf-8") as f:
                        for r in rows:
                            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            meta = build_human_eval_items(root, n_per_benchmark=2, seed=SEED)
            self.assertEqual(meta["n_items"], 4)
            items = read_jsonl(root / "human_eval" / "items.jsonl")
            key = json.loads((root / "human_eval" / "key.json").read_text(encoding="utf-8"))
            self.assertTrue(all("pamoja_side" not in it and "system" not in it for it in items))
            self.assertEqual(set(it["item_id"] for it in items), set(key))
            self.assertEqual(summarize_human_eval(root)["status"], "no_annotations")
            # simulate annotator always picking whichever side holds PamojaRAG
            ann = root / "human_eval" / "annotations.jsonl"
            with ann.open("w", encoding="utf-8") as f:
                for item_id, info in key.items():
                    f.write(json.dumps({"item_id": item_id, "choice": info["pamoja_side"]}) + "\n")
            summary = summarize_human_eval(root)
            self.assertEqual(summary["status"], "annotated")
            self.assertEqual(summary["overall"]["pamoja_win"], 4)
            self.assertEqual(summary["overall"]["win_rate"], 1.0)
            self.assertEqual(summary["by_benchmark"]["tydi_sw"]["n"], 2)


if __name__ == "__main__":
    unittest.main()
