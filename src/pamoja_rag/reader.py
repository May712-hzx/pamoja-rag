"""Extractive span reader with few-shot pairwise feature calibration."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .calibration import ListwiseRanker
from .embedder import OnnxEmbedder
from .text import (NUMBER_WORDS, SW_STOPWORDS, TIME_WORDS, answer_type_vector, content_tokens,
                   normalize_answer, split_sentences, token_f1, tokenize)

_SPAN_TOKEN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]+(?:['’][A-Za-zÀ-ÖØ-öø-ÿ0-9]+)?")

FEATURE_NAMES = [
    "span_len_log", "span_char_len_log", "q_span_cos", "q_sent_cos",
    "lex_cov_span", "lex_jac_span", "span_in_question", "q_cov_sentence",
    "sent_pos_norm", "sent_span_ratio", "span_idf_mean", "span_idf_sum_log",
    "span_cap_ratio", "span_has_digit", "span_has_year", "span_has_num_word",
    "cue_who_cap", "cue_who_role", "cue_where_cap", "cue_where_word",
    "cue_when_time", "cue_count_num", "cue_what_content", "cue_why_cue",
    "passage_score_norm", "passage_rank_prior", "path_prior", "passage_rerank_norm",
    "q_span_cos_z", "q_sent_cos_z", "sent_is_heading", "span_full_cap_run",
    "after_name_cue", "after_prep",
]

HEURISTIC_WEIGHTS = {
    "span_len_log": -0.10, "span_char_len_log": -0.02,
    "q_span_cos": 1.00, "q_sent_cos": 0.30,
    "lex_cov_span": 0.45, "lex_jac_span": 0.20, "span_in_question": -0.70,
    "q_cov_sentence": 0.12, "sent_pos_norm": -0.06, "sent_span_ratio": -0.04,
    "span_idf_mean": 0.10, "span_idf_sum_log": 0.04,
    "span_cap_ratio": 0.02, "span_has_digit": 0.0, "span_has_year": 0.0, "span_has_num_word": 0.0,
    "cue_who_cap": 0.24, "cue_who_role": 0.24, "cue_where_cap": 0.22, "cue_where_word": 0.18,
    "cue_when_time": 0.30, "cue_count_num": 0.30, "cue_what_content": 0.12, "cue_why_cue": 0.15,
    "passage_score_norm": 0.14, "passage_rank_prior": 0.10,
    "path_prior": 0.0, "passage_rerank_norm": 0.10,
    "q_span_cos_z": 0.12, "q_sent_cos_z": 0.05, "sent_is_heading": -0.25,
    "span_full_cap_run": 0.12, "after_name_cue": 0.22, "after_prep": 0.10,
}

NAME_CUES = {
    "was", "is", "are", "were", "called", "named", "known", "became", "dubbed",
    "ni", "ndiye", "alikuwa", "aliitwa", "anaitwa", "ilikuwa", "iliitwa",
    "walikuwa", "wanaitwa", "ameitwa", "aitwaye",
}
PREP_CUES = {
    "in", "at", "on", "from", "by", "of", "to", "into", "near", "within",
    "kwa", "katika", "chini", "juu", "karibu", "toka", "kutoka",
}


@dataclass
class SpanCandidate:
    text: str
    start: int
    end: int
    passage_idx: int
    passage_pid: str
    passage_rank: int
    sentence_idx: int
    sentence_text: str
    n_sentences: int
    n_words: int
    sentence_start: int = 0
    tokens: tuple[str, ...] = ()
    cheap: float = 0.0
    phase: str = "inference"


def _edge_content(word: str) -> bool:
    tokens = tokenize(word)
    if not tokens:
        return False
    return any((t not in SW_STOPWORDS and len(t) > 1) or any(ch.isdigit() for ch in t) for t in tokens)


def _is_cap_token(tok: str) -> bool:
    for ch in tok:
        if ch.isalpha():
            return ch.isupper()
    return False


def _heading_sentence(text: str) -> float:
    stripped = text.strip()
    if not stripped:
        return 0.0
    toks = tokenize(stripped)
    if len(toks) <= 6 and stripped[-1] not in ".!?:;":
        return 1.0
    return 0.0


def _zscore_vec(values: np.ndarray, clip: float = 3.0) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    std = float(arr.std())
    if std < 1e-6:
        return np.zeros_like(arr)
    return np.clip((arr - float(arr.mean())) / std, -clip, clip)


def _caps_ratio(text: str) -> float:
    words = [w for w in text.split() if any(ch.isalpha() for ch in w)]
    if not words:
        return 0.0
    return sum(1 for w in words if w[:1].isupper()) / len(words)


def _sentence_cue_score(qtype: str, sentence_text: str) -> float:
    s = sentence_text
    low = s.lower()
    words = s.split()
    has_cap = any(w[:1].isupper() for w in words[1:]) if len(words) > 1 else False
    has_digit = any(ch.isdigit() for ch in s)
    toks = tokenize(s)
    has_year = any(len(tok) == 4 and tok.isdigit() for tok in toks)
    has_time = any(tok in TIME_WORDS for tok in toks) or has_year
    has_num = has_digit or any(tok in NUMBER_WORDS for tok in toks)
    if qtype == "when":
        return 2.0 * has_time + 0.5 * has_digit
    if qtype == "count":
        return 2.0 * has_num + 0.5 * has_digit
    if qtype in ("who", "where"):
        return 1.5 * has_cap + 0.3 * ("," in s)
    if qtype == "why":
        return 0.6 * any(k in low for k in ("kwa sababu", "ili ", "because", "due to", "since"))
    return 0.2


class SpanReader:
    def __init__(self, embedder: OnnxEmbedder, idf_table: dict[str, float], idf_default: float,
                 max_span_words: int = 6, shortlist: int = 64, sentences_per_passage: int = 4,
                 passage_limit: int = 5, embed_cache: dict[str, np.ndarray] | None = None,
                 max_cache_entries: int = 50000) -> None:
        self.embedder = embedder
        self.idf_table = idf_table
        self.idf_default = idf_default
        self.max_span_words = max_span_words
        self.shortlist = shortlist
        self.sentences_per_passage = sentences_per_passage
        self.passage_limit = passage_limit
        self.embed_cache = embed_cache if embed_cache is not None else {}
        self.max_cache_entries = max_cache_entries
        self.ranker: ListwiseRanker | None = None
        self.train_stats: dict = {}

    # ---------- cached sentence/span embeddings ----------
    def _embed_passages(self, texts: list[str]) -> np.ndarray:
        missing = []
        seen = set()
        for t in texts:
            if t not in self.embed_cache and t not in seen:
                missing.append(t)
                seen.add(t)
        if missing:
            mat = self.embedder.embed(missing, prefix="passage", use_cache=False)
            for t, row in zip(missing, mat):
                self.embed_cache[t] = row
            while len(self.embed_cache) > self.max_cache_entries:
                self.embed_cache.pop(next(iter(self.embed_cache)))
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        return np.stack([self.embed_cache[t] for t in texts]).astype(np.float32)

    # ---------- candidate generation ----------
    def _generate(self, text: str, passage_idx: int, passage_pid: str, passage_rank: int,
                  keep_sentences: set[int] | None = None) -> list[SpanCandidate]:
        sents = split_sentences(text)
        out: list[SpanCandidate] = []
        for si, sent in enumerate(sents):
            if keep_sentences is not None and si not in keep_sentences:
                continue
            toks = [(m.group(0), sent["start"] + m.start(), sent["start"] + m.end())
                    for m in _SPAN_TOKEN_RE.finditer(sent["text"])]
            n = len(toks)
            if n == 0:
                continue
            for i in range(n):
                if not _edge_content(toks[i][0]):
                    continue
                for length in range(1, self.max_span_words + 1):
                    j = i + length - 1
                    if j >= n:
                        break
                    if not _edge_content(toks[j][0]):
                        continue
                    start = toks[i][1]
                    end = toks[j][2]
                    span_text = text[start:end]
                    if len(span_text) > 90 or "\n" in span_text:
                        break
                    out.append(SpanCandidate(
                        text=span_text, start=start, end=end,
                        passage_idx=passage_idx, passage_pid=passage_pid,
                        passage_rank=passage_rank, sentence_idx=si,
                        sentence_text=sent["text"], n_sentences=len(sents), n_words=length,
                        sentence_start=int(sent["start"]),
                        tokens=tuple(t[0].lower() for t in toks[i:j + 1]),
                    ))
        return out

    def _select_sentences(self, text: str, q_content: set[str], qtype: str,
                          sent_cos_by_si: list[float] | None) -> tuple[set[int], list[dict]]:
        sents = split_sentences(text)
        if len(sents) <= self.sentences_per_passage:
            return set(range(len(sents))), sents
        n_q = max(len(q_content), 1)
        scores = []
        for si, sent in enumerate(sents):
            sent_content = set(content_tokens(sent["text"]))
            lex = len(q_content & sent_content) / n_q
            cue = _sentence_cue_score(qtype, sent["text"])
            cos = sent_cos_by_si[si] if sent_cos_by_si is not None else 0.0
            scores.append(cos + 0.15 * lex + 0.04 * cue - 0.008 * si)
        order = sorted(range(len(sents)), key=lambda si: -scores[si])[:self.sentences_per_passage]
        return set(order), sents

    def _cheap_score(self, cand: SpanCandidate, q_content: set[str], qtype: str,
                     rerank_norm: float, base_score_norm: float, path_prior: float,
                     q_norm: str = "", sent_cos: float = 0.0) -> float:
        span_content = {t for t in cand.tokens if t not in SW_STOPWORDS and len(t) > 1}
        lex_cov = len(q_content & span_content) / max(len(q_content), 1)
        cue = sum(answer_type_vector(qtype, cand.text).values())
        idf = np.mean([self.idf_table.get(t, self.idf_default) for t in cand.tokens]) if cand.tokens else 0.0
        idf_norm = float(idf) / max(self.idf_default, 1e-6)
        cn = normalize_answer(cand.text)
        in_q = 1.0 if cn and cn in q_norm else 0.0
        len_pen = abs(cand.n_words - 2.0) * 0.07 + max(0, cand.n_words - 4) * 0.10
        return float(
            1.25 * sent_cos + 0.55 * cue + 0.30 * lex_cov + 0.08 * idf_norm
            + 0.45 * rerank_norm + 0.12 * base_score_norm + 0.10 * path_prior
            - 0.30 * in_q - len_pen
        )

    # ---------- candidate selection ----------
    def _select_candidates(self, passages: list[dict], passage_meta: list[dict], question: str, qtype: str,
                           q_emb: np.ndarray | None = None) -> list[SpanCandidate]:
        passages = passages[:self.passage_limit]
        passage_meta = passage_meta[:self.passage_limit]
        q_content = set(content_tokens(question))
        q_norm = normalize_answer(question)
        # embed all sentences of the candidate passages once (cache shared across queries/configs)
        sent_lookup: dict[str, float] | None = None
        if q_emb is not None:
            all_texts = []
            for p in passages:
                all_texts.extend(s["text"] for s in split_sentences(p["text"]))
            unique = list(dict.fromkeys(all_texts))
            if unique:
                mat = self._embed_passages(unique)
                q = np.asarray(q_emb, dtype=np.float32).reshape(-1)
                cosines = mat @ q
                sent_lookup = {t: float(c) for t, c in zip(unique, cosines)}
        selected: list[SpanCandidate] = []
        for rank, (p, meta) in enumerate(zip(passages, passage_meta)):
            text = p["text"]
            sents = split_sentences(text)
            cos_by_si = [sent_lookup[s["text"]] for s in sents] if sent_lookup is not None else None
            keep, _ = self._select_sentences(text, q_content, qtype, cos_by_si)
            cands = self._generate(text, int(p["idx"]), p["pid"], rank, keep_sentences=keep)
            for c in cands:
                sent_cos = cos_by_si[c.sentence_idx] if cos_by_si is not None else 0.0
                c.cheap = self._cheap_score(c, q_content, qtype, meta["rerank_norm"], meta["base_score_norm"],
                                            meta["path_prior"], q_norm, sent_cos)
                selected.append(c)
        dedup: dict[tuple[str, int, int], SpanCandidate] = {}
        for c in selected:
            dedup.setdefault((c.passage_pid, c.start, c.end), c)
        cands = list(dedup.values())
        cands.sort(key=lambda c: -c.cheap)
        short = cands[:self.shortlist]
        for rank in range(len(passages)):
            have = [c for c in short if c.passage_rank == rank]
            if len(have) >= 3:
                continue
            extra = [c for c in cands if c.passage_rank == rank and c not in short][:3 - len(have)]
            short.extend(extra)
        return short

    # ---------- feature extraction ----------
    def _featurize(self, cands: list[SpanCandidate], question: str, qtype: str, q_emb: np.ndarray,
                   passage_meta: list[dict], neutral_context: bool = False) -> np.ndarray:
        if not cands:
            return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
        q_norm = normalize_answer(question)
        q_content = set(content_tokens(question))
        n_q = max(len(q_content), 1)
        span_emb = self._embed_passages([c.text for c in cands])
        sent_emb = self._embed_passages([c.sentence_text for c in cands])
        q = np.asarray(q_emb, dtype=np.float32).reshape(-1)
        span_cos = span_emb @ q
        sent_cos = sent_emb @ q
        span_cos_z = _zscore_vec(span_cos)
        sent_cos_z = _zscore_vec(sent_cos)
        heading_cache: dict[str, float] = {}
        rows = np.zeros((len(cands), len(FEATURE_NAMES)), dtype=np.float64)
        for r, c in enumerate(cands):
            span_tokens = tokenize(c.text)
            span_content = {t for t in span_tokens if t not in SW_STOPWORDS and len(t) > 1}
            sent_content = {t for t in tokenize(c.sentence_text) if t not in SW_STOPWORDS and len(t) > 1}
            inter = q_content & span_content
            lex_cov = len(inter) / n_q
            lex_jac = len(inter) / max(len(q_content | span_content), 1)
            span_norm = normalize_answer(c.text)
            in_q = 1.0 if span_norm and span_norm in q_norm else 0.0
            sent_cov = len(q_content & sent_content) / n_q
            sent_pos = c.sentence_idx / max(c.n_sentences - 1, 1)
            sent_nwords = max(len(tokenize(c.sentence_text)), 1)
            idf_vals = [self.idf_table.get(t, self.idf_default) for t in span_tokens]
            idf_mean = float(np.mean(idf_vals)) if idf_vals else 0.0
            idf_sum_log = float(np.log1p(np.sum(idf_vals)))
            caps = _caps_ratio(c.text)
            has_digit = float(any(ch.isdigit() for ch in c.text))
            has_year = float(any(len(t) == 4 and t.isdigit() for t in span_tokens))
            has_num_word = float(any(t in NUMBER_WORDS for t in span_tokens))
            cues = answer_type_vector(qtype, c.text)
            meta = passage_meta[c.passage_rank]
            if c.sentence_text not in heading_cache:
                heading_cache[c.sentence_text] = _heading_sentence(c.sentence_text)
            sent_toks = [(m.group(0), c.sentence_start + m.start(), c.sentence_start + m.end())
                         for m in _SPAN_TOKEN_RE.finditer(c.sentence_text)]
            in_span = [i for i, (_, ts, te) in enumerate(sent_toks) if te > c.start and ts < c.end]
            full_cap_run = 0.0
            after_name = 0.0
            after_prep = 0.0
            if in_span:
                i0, i1 = in_span[0], in_span[-1]
                cap_flags = [_is_cap_token(tok) for tok, _, _ in sent_toks]
                span_caps = [cap_flags[i] for i in range(i0, i1 + 1)
                             if any(ch.isalpha() for ch in sent_toks[i][0])]
                if span_caps and all(span_caps):
                    left_ok = i0 == 0 or not cap_flags[i0 - 1]
                    right_ok = i1 == len(sent_toks) - 1 or not cap_flags[i1 + 1]
                    full_cap_run = float(left_ok and right_ok)
                if i0 > 0:
                    prev = sent_toks[i0 - 1][0].lower()
                    after_name = float(prev in NAME_CUES)
                    after_prep = float(prev in PREP_CUES)
            if neutral_context:
                base_norm = rerank_norm = path_prior = rank_prior = 0.0
            else:
                base_norm = meta["base_score_norm"]
                rerank_norm = meta["rerank_norm"]
                path_prior = meta["path_prior"]
                rank_prior = 1.0 / (1.0 + c.passage_rank)
            rows[r] = [
                np.log1p(c.n_words), np.log1p(len(c.text)), span_cos[r], sent_cos[r],
                lex_cov, lex_jac, in_q, sent_cov, sent_pos, c.n_words / sent_nwords,
                idf_mean, idf_sum_log, caps, has_digit, has_year, has_num_word,
                cues["who_cap"], cues["who_role"], cues["where_cap"], cues["where_word"],
                cues["when_time"], cues["count_num"], cues["what_content"], cues["why_cue"],
                base_norm, rank_prior, path_prior, rerank_norm,
                span_cos_z[r], sent_cos_z[r], heading_cache[c.sentence_text],
                full_cap_run, after_name, after_prep,
            ]
        return rows.astype(np.float32)

    def heuristic_scores(self, feats: np.ndarray) -> np.ndarray:
        w = np.array([HEURISTIC_WEIGHTS[name] for name in FEATURE_NAMES], dtype=np.float64)
        return (np.asarray(feats, dtype=np.float64) @ w).astype(np.float64)

    # ---------- training ----------
    @staticmethod
    def _match_gold(cands: list[SpanCandidate], gold_pids: set[str], gold_spans: list[dict],
                    gold_texts: list[str]) -> set[int]:
        norm_golds = {normalize_answer(t) for t in list(gold_texts) + [s.get("text", "") for s in gold_spans]}
        norm_golds.discard("")
        offsets = {(int(s["start"]), int(s["end"])) for s in gold_spans
                   if s.get("start", -1) >= 0 and s.get("end", -1) > s.get("start", -1)
                   and s.get("aligned", True)}
        pos: set[int] = set()
        for i, c in enumerate(cands):
            if c.passage_pid not in gold_pids:
                continue
            cn = normalize_answer(c.text)
            if not cn:
                continue
            if cn in norm_golds or (c.start, c.end) in offsets:
                pos.add(i)
                continue
            if any(token_f1(c.text, [g]) >= 0.9 for g in norm_golds):
                pos.add(i)
        return pos

    def _resolve_gold_passage(self, ex: dict) -> tuple[list[dict], list[dict], int | None]:
        passages = list(ex["passages"])
        metas = list(ex["passage_meta"])
        gold_pid = ex.get("gold_pid")
        neutral_meta = {"base_score_norm": 0.0, "rerank_norm": 0.0, "path_prior": 0.0}
        gold_rank = next((i for i, p in enumerate(passages) if p["pid"] == gold_pid), None)
        if gold_rank is None and ex.get("gold_passage") is not None:
            if len(passages) >= self.passage_limit:
                passages = passages[:self.passage_limit - 1]
                metas = metas[:self.passage_limit - 1]
            passages.append(ex["gold_passage"])
            metas.append(ex.get("gold_meta") or neutral_meta)
            gold_rank = len(passages) - 1
        if gold_rank is not None and gold_rank >= self.passage_limit:
            passages = passages[:self.passage_limit - 1] + [passages[gold_rank]]
            metas = metas[:self.passage_limit - 1] + [metas[gold_rank]]
            gold_rank = len(passages) - 1
        # keep supplied passages within the reader window
        if gold_rank is not None and len(passages) > self.passage_limit:
            passages = passages[:self.passage_limit]
            metas = metas[:self.passage_limit]
        return passages, metas, gold_rank

    def _forced_gold_candidates(self, gp: dict, gtext: str, gold_pid: str, gold_rank: int,
                                gold_spans: list[dict], gold_texts: list[str]) -> list[SpanCandidate]:
        sents = split_sentences(gtext)
        forced: list[SpanCandidate] = []

        def make_candidate(adj_start: int, adj_end: int) -> SpanCandidate | None:
            if adj_start < 0 or adj_end <= adj_start or adj_end > len(gtext):
                return None
            span_text = gtext[adj_start:adj_end]
            if not span_text.strip():
                return None
            sidx, stext = 0, sents[0]["text"] if sents else span_text
            for si, sent in enumerate(sents):
                if sent["start"] <= adj_start < sent["end"] + 1:
                    sidx, stext = si, sent["text"]
                    break
            sstart = int(sents[sidx]["start"]) if sents else 0
            return SpanCandidate(
                text=span_text, start=adj_start, end=adj_end,
                passage_idx=int(gp["idx"]), passage_pid=str(gold_pid), passage_rank=gold_rank,
                sentence_idx=sidx, sentence_text=stext, n_sentences=len(sents),
                n_words=len(tokenize(span_text)), sentence_start=sstart,
                tokens=tuple(tokenize(span_text)), phase="forced_gold",
            )

        for sp in gold_spans:
            st, en = int(sp["start"]), int(sp["end"])
            if st < 0 or en <= st or en > len(gtext):
                continue
            raw = gtext[st:en]
            adj_start = st + (len(raw) - len(raw.lstrip()))
            span_text = raw.strip()
            c = make_candidate(adj_start, adj_start + len(span_text))
            if c is not None:
                forced.append(c)
        if not forced and gold_texts:
            for gt in gold_texts:
                pos = gtext.find(gt)
                if pos < 0 or not gt.strip():
                    continue
                raw = gtext[pos:pos + len(gt)]
                adj_start = pos + (len(raw) - len(raw.lstrip()))
                c = make_candidate(adj_start, adj_start + len(gt.strip()))
                if c is not None:
                    forced.append(c)
                break
        seen = set()
        uniq = []
        for c in forced:
            key = (c.start, c.end)
            if key not in seen:
                seen.add(key)
                uniq.append(c)
        return uniq

    def build_training_lists(self, examples: list[dict]) -> tuple[list[np.ndarray], list[list[int]], dict]:
        feature_lists: list[np.ndarray] = []
        pos_lists: list[list[int]] = []
        n_forced = 0
        n_pos_generated = 0
        n_skipped = 0
        n_candidates_total = 0
        for ex in examples:
            passages, metas, gold_rank = self._resolve_gold_passage(ex)
            if gold_rank is None:
                n_skipped += 1
                continue
            cands = self._select_candidates(passages, metas, ex["question"], ex["qtype"],
                                            q_emb=ex.get("question_emb"))
            gold_pid = ex.get("gold_pid")
            gold_pids = set(ex.get("gold_pids", [])) | {gold_pid}
            gold_spans = [sp for sp in ex.get("gold_spans", [])
                          if sp.get("start", -1) >= 0 and sp.get("aligned", True)]
            gold_texts = list(ex.get("gold_answers", []))
            pos_idx = self._match_gold(cands, gold_pids, gold_spans, gold_texts)
            neutral_context = not pos_idx
            if pos_idx:
                combined = cands
                pos_list = sorted(pos_idx)
                n_pos_generated += len(pos_list)
            else:
                gp = passages[gold_rank]
                forced = self._forced_gold_candidates(gp, gp["text"], str(gold_pid), gold_rank,
                                                      gold_spans, gold_texts)
                if not forced:
                    n_skipped += 1
                    continue
                combined = cands + forced
                pos_list = list(range(len(cands), len(combined)))
                n_forced += len(forced)
            if len(pos_list) >= len(combined):
                n_skipped += 1
                continue
            # when the gold passage is outside the retrieved window, passage-rank/path
            # features would spuriously correlate with the appended forced gold span
            feats = self._featurize(combined, ex["question"], ex["qtype"], ex["question_emb"], metas,
                                    neutral_context=neutral_context)
            feature_lists.append(feats)
            pos_lists.append(pos_list)
            n_candidates_total += len(combined)
        if not feature_lists:
            raise RuntimeError("Reader training data contains no usable candidate lists.")
        stats = {
            "n_examples": len(examples), "n_used_examples": len(feature_lists),
            "n_skipped_examples": n_skipped, "n_positive_rows": int(sum(len(p) for p in pos_lists)),
            "n_negative_rows": int(n_candidates_total - sum(len(p) for p in pos_lists)),
            "n_candidates_total": n_candidates_total,
            "n_forced_gold": n_forced, "n_positive_from_generated": n_pos_generated,
        }
        self.train_stats = stats
        return feature_lists, pos_lists, stats

    def fit(self, examples: list[dict], l2: float = 1.0, clip: float = 4.0,
            temperature: float = 1.0) -> dict:
        lists, pos_lists, stats = self.build_training_lists(examples)
        all_feats = np.vstack([f for f in lists if len(f)])
        std = np.maximum(all_feats.std(axis=0), 1e-6)
        prior_raw = np.array([HEURISTIC_WEIGHTS[name] for name in FEATURE_NAMES], dtype=np.float64)
        prior = prior_raw * std
        self.ranker = ListwiseRanker(l2=l2, clip=clip, temperature=temperature)
        self.ranker.fit(lists, pos_lists, FEATURE_NAMES, prior_weights=prior)
        stats.update({"l2": l2, "clip": clip, "temperature": temperature})
        self.train_stats = stats
        return stats

    # ---------- inference ----------
    def predict(self, question: str, qtype: str, q_emb: np.ndarray, passages: list[dict],
                passage_meta: list[dict], mode: str = "calibrated", top_n: int = 5) -> dict:
        cands = self._select_candidates(passages, passage_meta, question, qtype, q_emb=q_emb)
        if not cands:
            return {"answer": "", "passage_rank": -1, "passage_pid": "", "score": float("-inf"),
                    "top_candidates": [], "n_candidates": 0}
        feats = self._featurize(cands, question, qtype, q_emb, passage_meta[:self.passage_limit])
        if mode == "calibrated" and self.ranker is not None:
            scores = self.ranker.score(feats)
        else:
            scores = self.heuristic_scores(feats)
        order = np.argsort(-scores)
        best = int(order[0])
        top = [{"text": cands[i].text, "score": float(scores[i]),
                "passage_rank": cands[i].passage_rank, "passage_pid": cands[i].passage_pid}
               for i in order[:top_n]]
        return {"answer": cands[best].text, "passage_rank": cands[best].passage_rank,
                "passage_pid": cands[best].passage_pid, "score": float(scores[best]),
                "top_candidates": top, "n_candidates": len(cands),
                "best_candidate": cands[best], "features": feats[best].tolist()}
