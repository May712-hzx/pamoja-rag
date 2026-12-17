"""Evidence path search over the passage graph: weighted A* and PUCT-MCTS."""

from __future__ import annotations

import hashlib
import math

import numpy as np

from .config import SearchConfig
from .graph import PassageGraph


def _stable_seed(*parts) -> int:
    raw = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.md5(raw).digest()[:4], "little")


class PathSearcher:
    def __init__(self, graph: PassageGraph, config: SearchConfig | None = None, seed: int = 2026) -> None:
        self.graph = graph
        self.config = config or SearchConfig()
        self.seed = seed
        self._edges = [[(j, w) for j, w in nbrs] for nbrs in graph.neighbors]

    # ---------- path scoring ----------
    def _path_features(self, path: tuple[int, ...], rel: np.ndarray, q_tokens: set[str]) -> dict:
        anchor = float(rel[path[0]])
        terminal = float(rel[path[-1]])
        if len(path) == 1:
            coherence = 0.0
        else:
            coherence = sum(self._edge_weight(path[i], path[i + 1]) for i in range(len(path) - 1)) / (len(path) - 1)
        if q_tokens:
            union: set[str] = set()
            for node in path:
                union |= self.graph.token_sets[node]
            coverage = len(q_tokens & union) / len(q_tokens)
        else:
            coverage = 0.0
        c = self.config
        score = (c.w_anchor * anchor + c.w_terminal * terminal + c.w_coherence * coherence
                 + c.w_coverage * coverage - c.length_penalty * (len(path) - 1))
        return {"score": float(score), "anchor": anchor, "terminal": terminal,
                "coherence": float(coherence), "coverage": float(coverage), "length": len(path)}

    def _edge_weight(self, a: int, b: int) -> float:
        for j, w in self._edges[a]:
            if j == b:
                return w
        return 0.0

    def _make_path_record(self, path: tuple[int, ...], rel: np.ndarray, q_tokens: set[str], source: str) -> dict:
        feats = self._path_features(path, rel, q_tokens)
        return {"nodes": list(path), **feats, "source": source}

    # ---------- weighted A* ----------
    def _heuristic(self, path: tuple[int, ...], rel: np.ndarray, q_tokens: set[str], coverage: float) -> float:
        c = self.config
        if len(path) >= c.max_depth:
            return 0.0
        end = path[-1]
        in_path = set(path)
        best_gain = 0.0
        for j, w in self._edges[end]:
            if j in in_path:
                continue
            edge_term = c.w_coherence * max(0.0, w - 0.0) * 0.5
            rel_term = c.w_terminal * max(0.0, float(rel[j]) - float(rel[end]))
            cov_gain = 0.0
            if q_tokens:
                new_cov = len(q_tokens & self.graph.token_sets[j]) / len(q_tokens)
                cov_gain = c.w_coverage * max(0.0, new_cov - coverage)
            gain = rel_term + edge_term + cov_gain - c.length_penalty
            if gain > best_gain:
                best_gain = gain
        return c.w_heuristic * best_gain

    def search_astar(self, rel: np.ndarray, q_tokens: set[str], query_id: str = "") -> dict:
        c = self.config
        n = len(rel)
        anchors = self._pick_anchors(rel)
        rng = np.random.default_rng(_stable_seed(self.seed, query_id))
        heap: list[tuple[float, int, tuple[int, ...]]] = []
        counter = 0
        seen: set[tuple[int, ...]] = set()
        for a in anchors:
            path = (int(a),)
            seen.add(path)
            f = self._path_features(path, rel, q_tokens)["score"] + self._heuristic(path, rel, q_tokens, 0.0)
            # tiny random tie-break keeps the search deterministic per seed yet not biased by node order
            tie = float(rng.random()) * 1e-9
            heap.append((-(f + tie), counter, path))
            counter += 1
        import heapq
        heapq.heapify(heap)
        paths: list[tuple[int, ...]] = []
        expansions = 0
        max_expansions = max(c.astar_expansions, c.anchors)
        while heap and expansions < max_expansions:
            neg_f, _, path = heapq.heappop(heap)
            expansions += 1
            paths.append(path)
            if len(path) >= c.max_depth:
                continue
            end = path[-1]
            in_path = set(path)
            feats = self._path_features(path, rel, q_tokens)
            for j, _w in self._edges[end]:
                if j in in_path:
                    continue
                new_path = path + (int(j),)
                if new_path in seen:
                    continue
                seen.add(new_path)
                nf_feats = self._path_features(new_path, rel, q_tokens)
                f = nf_feats["score"] + self._heuristic(new_path, rel, q_tokens, nf_feats["coverage"])
                tie = float(rng.random()) * 1e-9
                heapq.heappush(heap, (-(f + tie), counter, new_path))
                counter += 1
                if counter > c.astar_expansions * 12:
                    break
        records = [self._make_path_record(p, rel, q_tokens, "astar") for p in paths]
        records.sort(key=lambda r: -r["score"])
        return {"paths": records, "expansions": expansions, "pushes": counter, "anchors": [int(a) for a in anchors]}

    # ---------- PUCT-MCTS ----------
    class _Node:
        __slots__ = ("path", "parent", "children", "visits", "value_sum", "prior")

        def __init__(self, path: tuple[int, ...], parent: "_Node | None", prior: float) -> None:
            self.path = path
            self.parent = parent
            self.children: dict[int, "PathSearcher._Node"] = {}
            self.visits = 0
            self.value_sum = 0.0
            self.prior = prior

    def _eligible_actions(self, node: "_Node", rel: np.ndarray, anchors: list[int]) -> list[tuple[int, float, float]]:
        """Returns (next_node, edge_weight, prior) for unvisited extensions."""
        c = self.config
        if not node.path:
            weights = np.array([max(float(rel[a]), 1e-6) for a in anchors], dtype=np.float64)
            probs = weights / weights.sum()
            return [(int(a), 1.0, float(p)) for a, p in zip(anchors, probs)]
        if len(node.path) >= c.max_depth:
            return []
        end = node.path[-1]
        in_path = set(node.path)
        actions = []
        for j, w in self._edges[end]:
            if j in in_path:
                continue
            actions.append((int(j), float(w), float(w) * (0.25 + max(float(rel[j]), 0.0))))
        total = sum(p for _, _, p in actions)
        if total <= 0:
            return [(j, w, 1.0 / max(len(actions), 1)) for j, w, _ in actions]
        return [(j, w, p / total) for j, w, p in actions]

    def _normalize_reward(self, score: float) -> float:
        return float(np.clip((score + 0.25) / 1.25, 0.0, 1.0))

    def _ensure_children(self, node: "_Node", rel: np.ndarray, anchors: list[int]) -> None:
        if node.children and node.path and len(node.path) >= self.config.max_depth:
            return
        if node.children:
            return
        for j, _w, prior in self._eligible_actions(node, rel, anchors):
            node.children[j] = PathSearcher._Node(node.path + (j,), node, prior)

    def _select(self, node: "_Node", rel: np.ndarray, anchors: list[int]) -> "_Node":
        c = self.config
        self._ensure_children(node, rel, anchors)
        total_visits = max(node.visits, 1)
        best = None
        best_score = -1e18
        sqrt_total = math.sqrt(total_visits)
        for child in node.children.values():
            if child.visits == 0:
                q = self._normalize_reward(self._path_features(child.path, rel, self.q_tokens)["score"])
            else:
                q = child.value_sum / child.visits
            u = c.c_puct * child.prior * sqrt_total / (1.0 + child.visits)
            val = q + u
            if val > best_score:
                best_score = val
                best = child
        assert best is not None
        return best

    def _rollout(self, path: tuple[int, ...], rel: np.ndarray, rng: np.random.Generator) -> tuple[int, ...]:
        c = self.config
        current = path
        while len(current) < c.max_depth:
            end = current[-1]
            in_path = set(current)
            options = [(j, w * (0.25 + max(float(rel[j]), 0.0))) for j, w in self._edges[end] if j not in in_path]
            if not options:
                break
            probs = np.array([o[1] for o in options], dtype=np.float64)
            if probs.sum() <= 0:
                probs = np.ones(len(options))
            probs = probs / probs.sum()
            pick = int(rng.choice(len(options), p=probs))
            current = current + (int(options[pick][0]),)
        return current

    def search_mcts(self, rel: np.ndarray, q_tokens: set[str], query_id: str = "",
                    warm_paths: list[tuple[int, ...]] | None = None) -> dict:
        c = self.config
        self.q_tokens = q_tokens
        anchors = self._pick_anchors(rel)
        rng = np.random.default_rng(_stable_seed(self.seed, "mcts", query_id))
        root = PathSearcher._Node((), None, 1.0)
        self._ensure_children(root, rel, anchors)
        # optional warm start from A* paths
        if warm_paths:
            for wp in warm_paths:
                node = root
                for step, nxt in enumerate(wp):
                    self._ensure_children(node, rel, anchors)
                    if nxt not in node.children:
                        break
                    node = node.children[nxt]
                    if step == len(wp) - 1:
                        reward = self._normalize_reward(self._path_features(wp, rel, q_tokens)["score"])
                        cur = node
                        while cur is not None:
                            cur.visits += 1
                            cur.value_sum += reward
                            cur = cur.parent
        for _ in range(c.mcts_simulations):
            node = root
            while True:
                if len(node.path) >= c.max_depth:
                    break
                self._ensure_children(node, rel, anchors)
                if not node.children:
                    break
                # standard PUCT: expand one child per simulation along the visited path
                node = self._select(node, rel, anchors)
                # stop if the selected node was previously unvisited -> rollout from here
                if node.visits == 0:
                    break
            rollout_path = self._rollout(node.path, rel, rng) if node.path else node.path
            if not rollout_path:
                rollout_path = (int(anchors[0]),)
            reward = self._normalize_reward(self._path_features(rollout_path, rel, q_tokens)["score"])
            cur = node if node.path else root
            while cur is not None:
                cur.visits += 1
                cur.value_sum += reward
                cur = cur.parent
        records: list[dict] = []

        def collect(node: "_Node") -> None:
            for child in node.children.values():
                feats = self._path_features(child.path, rel, q_tokens)
                rec = {"nodes": list(child.path), **feats, "source": "mcts",
                       "visits": child.visits,
                       "q_value": (child.value_sum / child.visits) if child.visits else 0.0}
                records.append(rec)
                collect(child)

        collect(root)
        records.sort(key=lambda r: (-(r["q_value"] * 0.5 + max(r["score"], 0.0) * 0.5), -r["visits"]))
        total_visits = sum(r["visits"] for r in records)
        return {"paths": records, "simulations": c.mcts_simulations, "tree_nodes": len(records),
                "root_visits": root.visits, "leaf_visits": total_visits, "anchors": [int(a) for a in anchors]}

    # ---------- helpers ----------
    def _pick_anchors(self, rel: np.ndarray) -> list[int]:
        k = min(self.config.anchors, len(rel))
        # stable ordering for ties
        idx = np.argsort(-np.asarray(rel), kind="stable")[:k]
        return [int(i) for i in idx]

    def aggregate_paths(self, paths: list[dict], n_nodes: int, top_paths: int = 12) -> tuple[np.ndarray, list[dict]]:
        c = self.config
        prior = np.zeros(n_nodes, dtype=np.float64)
        max_score = max([max(p["score"], 1e-9) for p in paths], default=1.0)
        chosen = list(paths[:top_paths])
        # keep the best multi-hop paths in the shortlist even if singleton anchors crowd the top
        multi = [p for p in paths if len(p["nodes"]) > 1]
        if len(multi) < 4:
            pass
        else:
            in_chosen = sum(1 for p in chosen if len(p["nodes"]) > 1)
            if in_chosen < 4:
                chosen = chosen[:top_paths - 4]
                added = 0
                for p in multi:
                    if p not in chosen:
                        chosen.append(p)
                        added += 1
                    if added >= 4:
                        break
        for p in chosen:
            nodes = p["nodes"]
            L = len(nodes)
            norm = max(p["score"], 0.0) / max_score
            # anchors already have strong retrieval scores, so decay from the anchor toward supporting endpoints
            for pos, node in enumerate(nodes):
                weight = c.edge_decay ** pos
                val = norm * weight
                if val > prior[node]:
                    prior[node] = val
        return prior, chosen

    def search(self, rel: np.ndarray, q_tokens: set[str], mode: str = "astar+mcts",
               query_id: str = "") -> dict:
        mode = mode.lower()
        stats: dict = {}
        if mode in ("astar", "both", "astar+mcts", "a*", "astar_only"):
            a = self.search_astar(rel, q_tokens, query_id)
            paths = list(a["paths"])
            stats["astar"] = {"expansions": a["expansions"], "pushes": a["pushes"], "anchors": a["anchors"]}
            astar_top = [tuple(p["nodes"]) for p in a["paths"][:4]]
        else:
            paths = []
            astar_top = None
        if mode in ("mcts", "both", "astar+mcts", "mcts_only"):
            m = self.search_mcts(rel, q_tokens, query_id, warm_paths=astar_top if mode == "astar+mcts" else None)
            paths.extend(m["paths"])
            stats["mcts"] = {"simulations": m["simulations"], "tree_nodes": m["tree_nodes"],
                             "root_visits": m["root_visits"], "anchors": m["anchors"]}
        # deduplicate by node tuple, keeping the record with higher score (prefer MCTS diagnostics when merged)
        dedup: dict[tuple[int, ...], dict] = {}
        for p in paths:
            key = tuple(p["nodes"])
            if key not in dedup or p["score"] > dedup[key]["score"]:
                if key in dedup and "visits" in dedup[key] and "visits" not in p:
                    p = {**p, "visits": dedup[key]["visits"], "q_value": dedup[key].get("q_value")}
                dedup[key] = p
        merged = sorted(dedup.values(), key=lambda r: (-r["score"], -r.get("visits", 0)))
        prior, chosen = self.aggregate_paths(merged, len(self._edges))
        return {"paths": merged, "top_paths": chosen, "prior": prior, "stats": stats}
