"""CPU-only multilingual E5 embedding backed by ONNX Runtime."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .config import E5_MODEL_DIR, E5_ONNX_NAME, Settings


class OnnxEmbedder:
    """Encodes text with multilingual-e5-small (ONNX), mean pooling + L2 norm."""

    def __init__(
        self,
        model_dir: Path | str = E5_MODEL_DIR,
        onnx_name: str = E5_ONNX_NAME,
        max_length: int = 256,
        batch_size: int = 32,
        cache_dir: Path | str | None = None,
        threads: int | None = None,
    ) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.model_dir = Path(model_dir)
        self.onnx_name = onnx_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.cache_dir = Path(cache_dir) if cache_dir else None
        model_path = self.model_dir / onnx_name
        if not model_path.exists():
            raise FileNotFoundError(
                f"Embedding model not found: {model_path}. Run `python scripts/download_models.py` first."
            )
        tokenizer_path = self.model_dir / "tokenizer.json"
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding(pad_id=0, pad_token="<pad>")
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_names = {i.name for i in self.session.get_inputs()}
        self.dim = 384

    @classmethod
    def from_settings(cls, settings: Settings) -> "OnnxEmbedder":
        return cls(
            model_dir=settings.embed_dir,
            onnx_name=settings.embed_onnx,
            max_length=settings.max_length,
            batch_size=settings.batch_size,
            cache_dir=settings.cache_dir / "embeddings",
        )

    def _cache_paths(self, key: str) -> tuple[Path, Path]:
        assert self.cache_dir is not None
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"{digest}.npy", self.cache_dir / f"{digest}.json"

    def embed(
        self,
        texts: list[str],
        *,
        prefix: str = "passage",
        use_cache: bool = True,
        cache_tag: str | None = None,
        progress: bool = False,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        key = None
        if cache_tag:
            key = f"{self.onnx_name}|{self.max_length}|{prefix}|{cache_tag}|" + "\x1f".join(texts)
            if use_cache and self.cache_dir is not None:
                npy, meta = self._cache_paths(key)
                if npy.exists() and meta.exists():
                    arr = np.load(npy)
                    if arr.shape == (len(texts), self.dim):
                        return arr
        payload = [f"{prefix}: {t}" for t in texts]
        outputs: list[np.ndarray] = []
        start = time.perf_counter()
        for i in range(0, len(payload), self.batch_size):
            batch = payload[i:i + self.batch_size]
            encodings = self.tokenizer.encode_batch(batch)
            ids = np.asarray([e.ids for e in encodings], dtype=np.int64)
            mask = np.asarray([e.attention_mask for e in encodings], dtype=np.int64)
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = np.zeros_like(ids)
            hidden = self.session.run(None, feeds)[0]
            mask_f = mask[..., None].astype(np.float32)
            pooled = (hidden * mask_f).sum(axis=1) / np.maximum(mask_f.sum(axis=1), 1e-9)
            norms = np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9)
            outputs.append((pooled / norms).astype(np.float32))
            if progress and (i // self.batch_size) % 10 == 0:
                print(f"    embedded {min(i + self.batch_size, len(payload))}/{len(payload)}")
        result = np.vstack(outputs)
        if key is not None and use_cache and self.cache_dir is not None:
            npy, meta = self._cache_paths(key)
            npy.parent.mkdir(parents=True, exist_ok=True)
            np.save(npy, result)
            meta.write_text(
                json.dumps(
                    {"count": len(texts), "prefix": prefix, "model": self.onnx_name,
                     "seconds": round(time.perf_counter() - start, 3)},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        return result

    def embed_queries(self, texts: list[str], *, cache_tag: str | None = None,
                      prefix: str = "query", use_cache: bool = True) -> np.ndarray:
        return self.embed(texts, prefix=prefix, cache_tag=cache_tag, use_cache=use_cache)

    def embed_passages(self, texts: list[str], *, cache_tag: str | None = None,
                       prefix: str = "passage", use_cache: bool = True) -> np.ndarray:
        return self.embed(texts, prefix=prefix, cache_tag=cache_tag, use_cache=use_cache)


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.size == 0:
        return matrix.reshape((-1, 384)).astype(np.float32)
    norms = np.maximum(np.linalg.norm(matrix, axis=-1, keepdims=True), 1e-9)
    return (matrix / norms).astype(np.float32)
