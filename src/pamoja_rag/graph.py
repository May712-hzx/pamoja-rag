"""Passage graph for evidence path search."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .embedder import l2_normalize
from .text import SW_STOPWORDS, content_tokens, tokenize

_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ']+")


def extract_entities(title: str, text: str) -> set[str]:
    """Heuristic proper-noun set: title tokens plus mid-sentence capitalized tokens."""
    ents: set[str] = set()
    for tok in tokenize(title or ""):
        if len(tok) > 1 and tok not in SW_STOPWORDS:
            ents.add(tok)
    prev_char = ""
    for m in _WORD_RE.finditer(text or ""):
        word = m.group(0)
        if word[:1].isupper() and len(word) > 1 and word.lower() not in SW_STOPWORDS:
            start = m.start()
            prev = text[start - 1] if start > 0 else ""
            if prev and prev not in ".!?\n" and prev_char not in ".!?":
                ents.add(word.lower())
        prev_char = text[m.end() - 1] if m.end() > 0 else ""
    return ents


@dataclass
class PassageGraph:
    neighbors: list[list[tuple[int, float]]]
    token_sets: list[set[str]]
    entity_sets: list[set[str]]
    stats: dict

    def __len__(self) -> int:
        return len(self.neighbors)

    @classmethod
    def build(cls, corpus: list[dict], dense_emb: np.ndarray, top_k: int = 8,
              w_lexical: float = 0.45, w_entity: float = 0.25, w_dense: float = 0.30) -> "PassageGraph":
        n = len(corpus)
        texts = [((r.get("title") or "") + " " + r["text"]).strip() for r in corpus]
        token_sets = [set(content_tokens(t)) for t in texts]
        entity_sets = [extract_entities(r.get("title") or "", r["text"]) for r in corpus]

        vectorizer = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=True, sublinear_tf=True)
        x = vectorizer.fit_transform(texts)
        sim_lex = (x @ x.T).toarray().astype(np.float32)

        emb = l2_normalize(np.asarray(dense_emb, dtype=np.float32))
        sim_dense = (emb @ emb.T).astype(np.float32)

        entity_index: dict[str, list[int]] = defaultdict(list)
        for i, ents in enumerate(entity_sets):
            for e in ents:
                entity_index[e].append(i)
        overlap_counts: dict[tuple[int, int], int] = defaultdict(int)
        for docs in entity_index.values():
            if 1 < len(docs) <= 200:
                for a_pos in range(len(docs)):
                    i = docs[a_pos]
                    for b_pos in range(a_pos + 1, len(docs)):
                        j = docs[b_pos]
                        key = (i, j) if i < j else (j, i)
                        overlap_counts[key] += 1

        score = w_lexical * sim_lex + w_dense * sim_dense
        for (i, j), inter in overlap_counts.items():
            union = len(entity_sets[i]) + len(entity_sets[j]) - inter
            if union <= 0:
                continue
            jac = inter / union
            score[i, j] += w_entity * jac
            score[j, i] += w_entity * jac
        np.fill_diagonal(score, -np.inf)

        neighbors: list[list[tuple[int, float]]] = []
        pooled = []
        for i in range(n):
            row = score[i]
            k = min(top_k, n - 1)
            idx = np.argpartition(-row, k - 1)[:k]
            idx = idx[np.argsort(-row[idx])]
            pairs = [(int(j), float(max(row[j], 0.0))) for j in idx]
            neighbors.append(pairs)
            pooled.extend(w for _, w in pairs)
        stats = {
            "n_nodes": n,
            "top_k": top_k,
            "weights": {"lexical": w_lexical, "entity": w_entity, "dense": w_dense},
            "mean_edge_weight": float(np.mean(pooled)) if pooled else 0.0,
            "vocab_size": int(x.shape[1]),
            "entity_pairs": len(overlap_counts),
        }
        return cls(neighbors=neighbors, token_sets=token_sets, entity_sets=entity_sets, stats=stats)
