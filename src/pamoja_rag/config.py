"""Default paths and experiment settings for PamojaRAG."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
ARTIFACTS_DIR = ROOT / "artifacts"
RESULTS_DIR = ROOT / "results"
PAPER_DIR = ROOT / "paper"
FIGURES_DIR = PAPER_DIR / "figures"

E5_MODEL_DIR = MODELS_DIR / "multilingual-e5-small"
E5_ONNX_NAME = "model_O4.onnx"
NLI_MODEL_DIR = MODELS_DIR / "multilingual-minilmv2-nli"

SEED = 2026
BENCHMARKS = ("tydi_sw", "afriqa_sw")

BENCHMARK_LABELS = {
    "tydi_sw": "TyDiQA-SW（同语种抽取式问答）",
    "afriqa_sw": "AfriQA-SW（跨语种开放检索问答）",
}

RAW_FILES = {
    "tydi_train": RAW_DIR / "tydiqa" / "swahili-train.jsonl",
    "tydi_dev": RAW_DIR / "tydiqa" / "swahili-dev.jsonl",
    "afriqa_gold": RAW_DIR / "afriqa" / "gold_span_passages.afriqa.swa.en.test.json",
    "wiki_distractors": RAW_DIR / "wiki" / "en_random_distractors_1000.json",
}

PROCESSED_FILES = {
    name: {
        "corpus": PROCESSED_DIR / f"{name}_corpus.jsonl",
        "calibration": PROCESSED_DIR / f"{name}_calibration.jsonl",
        "test": PROCESSED_DIR / f"{name}_test.jsonl",
    }
    for name in BENCHMARKS
}
PROCESSED_STATS = PROCESSED_DIR / "stats.json"


@dataclass
class Settings:
    seed: int = SEED
    embed_dir: Path = E5_MODEL_DIR
    embed_onnx: str = E5_ONNX_NAME
    max_length: int = 256
    batch_size: int = 32
    calibration_k: int = 32
    top_k: int = 5
    reader_passages: int = 6
    cache_dir: Path = ARTIFACTS_DIR / "cache"
    results_dir: Path = RESULTS_DIR
    figures_dir: Path = FIGURES_DIR

    def as_dict(self) -> dict:
        data = {}
        for key, value in self.__dict__.items():
            data[key] = str(value) if isinstance(value, Path) else value
        return data


@dataclass
class SearchConfig:
    anchors: int = 8
    pool_size: int = 32
    neighbors: int = 8
    max_depth: int = 3
    astar_expansions: int = 96
    mcts_simulations: int = 64
    c_puct: float = 1.25
    edge_decay: float = 0.55
    length_penalty: float = 0.05
    w_anchor: float = 0.35
    w_terminal: float = 0.25
    w_coherence: float = 0.20
    w_coverage: float = 0.20
    w_heuristic: float = 0.85
    path_prior_blend: float = 0.50

    def as_dict(self) -> dict:
        return dict(self.__dict__)
