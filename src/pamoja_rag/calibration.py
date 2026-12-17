"""Few-shot feature calibration: whitening, metric scaling, score fusion, reader ranker."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .embedder import l2_normalize
from .retrieval import rrf_from_scores, zscore_rows


@dataclass
class Whitening:
    """PCA whitening fitted on unlabeled corpus embeddings."""

    mean: np.ndarray
    components: np.ndarray
    scales: np.ndarray
    explained_variance_ratio: np.ndarray
    keep_dim: int = 384

    @classmethod
    def fit(cls, passages: np.ndarray, variance_threshold: float = 0.95, eps: float = 1e-4) -> "Whitening":
        x = np.asarray(passages, dtype=np.float64)
        mean = x.mean(axis=0)
        centered = x - mean
        cov = (centered.T @ centered) / max(len(x) - 1, 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(-eigvals)
        eigvals = np.maximum(eigvals[order], 1e-12)
        eigvecs = eigvecs[:, order]
        ratio = eigvals / eigvals.sum()
        cum = np.cumsum(ratio)
        k = int(np.searchsorted(cum, variance_threshold) + 1)
        k = max(8, min(k, x.shape[1]))
        components = eigvecs[:, :k]
        scales = 1.0 / np.sqrt(eigvals[:k] + eps)
        # deterministic sign for reproducibility
        signs = np.sign(components[np.argmax(np.abs(components), axis=0), np.arange(k)])
        signs[signs == 0] = 1.0
        components = components * signs
        return cls(mean=mean, components=components, scales=scales,
                   explained_variance_ratio=ratio[:k], keep_dim=k)

    def transform(self, x: np.ndarray, normalize: bool = True) -> np.ndarray:
        z = (np.asarray(x, dtype=np.float64) - self.mean) @ self.components
        z = z * self.scales
        out = z.astype(np.float32)
        return l2_normalize(out) if normalize else out

    def to_dict(self) -> dict:
        return {"keep_dim": self.keep_dim, "explained_variance": float(self.explained_variance_ratio.sum())}


class FewShotMetricCalibrator:
    """Learns diagonal channel reliability weights from k labeled queries.

    Positive weights w = exp(theta) rescale whitened embedding dimensions; both
    queries and passages are transformed with the same weights and renormalized.
    The objective is listwise cross-entropy over one gold plus mined hard negatives
    with a Gaussian prior on theta.
    """

    def __init__(self, temperature: float = 0.08, l2: float = 0.08, bound: float = 1.25,
                 maxiter: int = 120) -> None:
        self.temperature = temperature
        self.l2 = l2
        self.bound = bound
        self.maxiter = maxiter
        self.theta_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self.initial_loss_: float | None = None
        self.final_loss_: float | None = None

    def fit(self, query_emb: np.ndarray, passage_emb: np.ndarray, candidate_lists: list[np.ndarray]) -> "FewShotMetricCalibrator":
        """candidate_lists[i] must contain candidate passage indices, with the gold at [0]."""
        q = np.asarray(query_emb, dtype=np.float64)
        p = np.asarray(passage_emb, dtype=np.float64)
        dim = q.shape[1]
        lists = [np.asarray(c, dtype=np.int64) for c in candidate_lists]

        def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            w = np.exp(theta)
            qw = q * w
            qn = np.linalg.norm(qw, axis=1, keepdims=True)
            a = qw / np.maximum(qn, 1e-12)
            loss = 0.0
            grad_w = np.zeros(dim, dtype=np.float64)
            for i, cand in enumerate(lists):
                if len(cand) == 0:
                    continue
                pw = p[cand] * w
                pn = np.linalg.norm(pw, axis=1, keepdims=True)
                b = pw / np.maximum(pn, 1e-12)
                s = b @ a[i]
                z = s / self.temperature
                z = z - z.max()
                ex = np.exp(z)
                prob = ex / ex.sum()
                gold_prob = max(float(prob[0]), 1e-12)
                loss += -np.log(gold_prob)
                gs = prob.copy()
                gs[0] -= 1.0
                gs /= self.temperature
                # d s_ij / d theta_d = w_d^2 * [2 q_d p_d/(qn pn) - s q_d^2/qn^2 - s p_d^2/pn^2]
                term1 = (q[i] / max(float(qn[i, 0]), 1e-12)) * ((gs[:, None] * p[cand] / pn).sum(axis=0))
                gs_s = float((gs * s).sum())
                term2 = (q[i] ** 2 / max(float(qn[i, 0] ** 2), 1e-12)) * gs_s
                term3 = (gs[:, None] * s[:, None] * (p[cand] ** 2) / (pn ** 2)).sum(axis=0)
                grad_w += (w ** 2) * (2.0 * term1 - term2 - term3)
            n = max(len(lists), 1)
            loss = loss / n + self.l2 * float(theta @ theta)
            grad_theta = grad_w / n + 2.0 * self.l2 * theta
            return loss, grad_theta

        x0 = np.zeros(dim, dtype=np.float64)
        self.initial_loss_ = float(loss_and_grad(x0)[0])
        res = minimize(
            loss_and_grad, x0, jac=True, method="L-BFGS-B",
            bounds=[(-self.bound, self.bound)] * dim,
            options={"maxiter": self.maxiter, "ftol": 1e-9},
        )
        self.theta_ = np.asarray(res.x, dtype=np.float64)
        self.weights_ = np.exp(self.theta_).astype(np.float32)
        self.final_loss_ = float(res.fun)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.weights_ is None:
            return l2_normalize(x)
        return l2_normalize(np.asarray(x, dtype=np.float32) * self.weights_[None, :])

    def score(self, query_emb: np.ndarray, passage_emb: np.ndarray) -> np.ndarray:
        return self.transform(query_emb) @ self.transform(passage_emb).T

    def to_dict(self) -> dict:
        if self.weights_ is None:
            return {}
        return {
            "temperature": self.temperature,
            "l2": self.l2,
            "initial_loss": self.initial_loss_,
            "final_loss": self.final_loss_,
            "weight_min": float(self.weights_.min()),
            "weight_max": float(self.weights_.max()),
            "weight_mean": float(self.weights_.mean()),
            "effective_dims": float((self.weights_ > 1.1).sum()),
        }


class FusionCalibrator:
    """Listwise-fitted non-negative fusion of retrieval channels."""

    def __init__(self, temperature: float = 2.0, l2: float = 0.35, maxiter: int = 150) -> None:
        self.temperature = temperature
        self.l2 = l2
        self.maxiter = maxiter
        self.weights_: np.ndarray | None = None
        self.prior_: np.ndarray | None = None
        self.channel_names_: list[str] = []

    def fit(self, features: list[np.ndarray], candidate_lists: list[np.ndarray],
            prior: np.ndarray, channel_names: list[str]) -> "FusionCalibrator":
        """features = list of (n_queries, n_passages) matrices, one per channel."""
        mats = [np.asarray(f, dtype=np.float64) for f in features]
        n_channels = len(mats)
        prior = np.asarray(prior, dtype=np.float64)
        self.prior_ = prior.copy()
        self.channel_names_ = list(channel_names)
        lists = [np.asarray(c, dtype=np.int64) for c in candidate_lists]

        def loss_and_grad(a: np.ndarray) -> tuple[float, np.ndarray]:
            loss = 0.0
            grad = np.zeros(n_channels, dtype=np.float64)
            n = max(len(lists), 1)
            for i, cand in enumerate(lists):
                if len(cand) == 0:
                    continue
                f = np.stack([m[i, cand] for m in mats], axis=1)  # (C, K)
                z = (f @ a) * self.temperature
                z = z - z.max()
                ex = np.exp(z)
                prob = ex / ex.sum()
                loss += -np.log(max(float(prob[0]), 1e-12))
                g = prob.copy()
                g[0] -= 1.0
                grad += f.T @ g * self.temperature
            loss = loss / n + self.l2 * float((a - prior) @ (a - prior))
            grad = grad / n + 2.0 * self.l2 * (a - prior)
            return loss, grad

        x0 = prior.copy()
        res = minimize(
            loss_and_grad, x0, jac=True, method="L-BFGS-B",
            bounds=[(0.0, 3.0)] * n_channels,
            options={"maxiter": self.maxiter, "ftol": 1e-10},
        )
        self.weights_ = np.asarray(res.x, dtype=np.float32)
        return self

    def combine(self, features: list[np.ndarray]) -> np.ndarray:
        assert self.weights_ is not None
        out = np.zeros_like(np.asarray(features[0], dtype=np.float32))
        for w, f in zip(self.weights_, features):
            out += float(w) * np.asarray(f, dtype=np.float32)
        return out

    def to_dict(self) -> dict:
        if self.weights_ is None:
            return {}
        return {name: float(w) for name, w in zip(self.channel_names_, self.weights_)}


class ListwiseRanker:
    """L2-regularized listwise softmax ranker over clipped standardized features."""

    def __init__(self, l2: float = 1.0, maxiter: int = 200, clip: float = 4.0, temperature: float = 1.0) -> None:
        self.l2 = l2
        self.maxiter = maxiter
        self.clip = clip
        self.temperature = temperature
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None
        self.prior_: np.ndarray | None = None
        self.bias_: float = 0.0
        self.feature_names_: list[str] = []

    def _standardize(self, x: np.ndarray) -> np.ndarray:
        z = (np.asarray(x, dtype=np.float64) - self.mean_) / self.std_
        return np.clip(z, -self.clip, self.clip)

    def fit(self, feature_lists: list[np.ndarray], pos_lists: list[list[int]],
            feature_names: list[str], prior_weights: np.ndarray | None = None) -> "ListwiseRanker":
        self.feature_names_ = list(feature_names)
        mats = [np.asarray(f, dtype=np.float64) for f in feature_lists if len(f)]
        if not mats:
            raise ValueError("No candidate lists were provided.")
        all_feats = np.vstack(mats)
        self.mean_ = all_feats.mean(axis=0)
        self.std_ = np.maximum(all_feats.std(axis=0), 1e-6)
        dim = all_feats.shape[1]
        if prior_weights is None:
            prior = np.zeros(dim, dtype=np.float64)
        else:
            prior = np.asarray(prior_weights, dtype=np.float64).copy()
            prior = np.where(np.isfinite(prior), prior, 0.0)
        self.prior_ = prior
        lists = []
        for feats, pos in zip(feature_lists, pos_lists):
            if not len(feats) or not pos:
                continue
            pos = [i for i in pos if 0 <= i < len(feats)]
            if not pos or len(pos) == len(feats):
                continue
            lists.append((self._standardize(feats), np.asarray(pos, dtype=np.int64)))
        if not lists:
            raise ValueError("No usable candidate lists for listwise training.")

        def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            w = params[:dim]
            b = params[dim]
            n = len(lists)
            loss = 0.0
            gw = np.zeros(dim, dtype=np.float64)
            gb = 0.0
            for z, pos in lists:
                logits = (z @ w + b) / self.temperature
                m = float(logits.max())
                ex = np.exp(logits - m)
                prob = ex / ex.sum()
                log_z = m + np.log(ex.sum())
                pos_logits = logits[pos]
                mp = float(pos_logits.max())
                log_pos = mp + np.log(np.exp(pos_logits - mp).sum())
                loss += log_z - log_pos
                g = prob.copy()
                g[pos] -= 1.0 / len(pos)
                gw += (z.T @ g) / self.temperature
                gb += float(g.sum()) / self.temperature
            loss = loss / n + self.l2 * float((w - prior) @ (w - prior))
            grad = np.concatenate([gw / n + 2.0 * self.l2 * (w - prior), [gb / n]])
            return float(loss), grad

        x0 = np.concatenate([prior, [0.0]])
        res = minimize(
            loss_and_grad, x0, jac=True, method="L-BFGS-B",
            options={"maxiter": self.maxiter, "ftol": 1e-10},
        )
        self.coef_ = np.asarray(res.x[:dim], dtype=np.float64)
        self.bias_ = float(res.x[dim])
        self.final_loss_ = float(res.fun)
        return self

    def score(self, features: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None
        z = self._standardize(features)
        return (z @ self.coef_ + self.bias_).astype(np.float64)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        logits = self.score(features)
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))

    def to_dict(self) -> dict:
        if self.coef_ is None:
            return {}
        return {
            "feature_names": self.feature_names_,
            "coef": [round(float(c), 4) for c in self.coef_],
            "bias": round(float(self.bias_), 4),
            "l2": self.l2,
            "clip": self.clip,
            "final_loss": round(float(getattr(self, "final_loss_", 0.0)), 4),
        }


class MarginPlattCalibrator:
    """Maps [top1 score, top2 score, margin] to answer-correct probability."""

    def __init__(self, l2: float = 0.5) -> None:
        self.l2 = l2
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None
        self.bias_ = 0.0

    @staticmethod
    def raw_features(top_scores: np.ndarray, second_scores: np.ndarray) -> np.ndarray:
        top = np.asarray(top_scores, dtype=np.float64)
        second = np.asarray(second_scores, dtype=np.float64)
        margin = top - second
        return np.stack([top, second, margin], axis=1)

    def fit(self, raw_features: np.ndarray, correct: np.ndarray) -> "MarginPlattCalibrator":
        x = np.asarray(raw_features, dtype=np.float64)
        y = np.asarray(correct, dtype=np.float64)
        self.mean_ = x.mean(axis=0)
        self.std_ = np.maximum(x.std(axis=0), 1e-6)
        xn = (x - self.mean_) / self.std_

        def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            w = params[:-1]
            b = params[-1]
            logits = xn @ w + b
            loss = np.logaddexp(0.0, logits).sum() - (y * logits).sum()
            loss = loss / len(y) + self.l2 * float(w @ w)
            prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
            diff = prob - y
            gw = xn.T @ diff / len(y) + 2.0 * self.l2 * w
            gb = float(diff.mean())
            return float(loss), np.concatenate([gw, [gb]])

        res = minimize(loss_and_grad, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B")
        self.coef_ = np.asarray(res.x[:-1], dtype=np.float64)
        self.bias_ = float(res.x[-1])
        return self

    def predict_proba(self, raw_features: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None
        xn = (np.asarray(raw_features, dtype=np.float64) - self.mean_) / self.std_
        logits = xn @ self.coef_ + self.bias_
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))


def expected_calibration_error(probs: np.ndarray, binary: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict]]:
    probs = np.asarray(probs, dtype=np.float64)
    binary = np.asarray(binary, dtype=np.float64)
    bins = []
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        n = int(mask.sum())
        if n == 0:
            bins.append({"lo": float(lo), "hi": float(hi), "n": 0, "conf": float((lo + hi) / 2), "acc": 0.0})
            continue
        conf = float(probs[mask].mean())
        acc = float(binary[mask].mean())
        ece += n / len(probs) * abs(acc - conf)
        bins.append({"lo": float(lo), "hi": float(hi), "n": n, "conf": conf, "acc": acc})
    return float(ece), bins
