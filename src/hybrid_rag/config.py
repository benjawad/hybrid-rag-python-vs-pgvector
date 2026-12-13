"""Paths and defaults shared by every command."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

# ObliQA (RegNLP), pinned to the commit the published results were produced with.
OBLIQA_REPO = "https://github.com/RegNLP/ObliQADataset"
OBLIQA_COMMIT = "c1b2c3c04aee1f6ce75f76106ce13af672d48e02"

DATA_DIR = Path(os.environ.get("HRAG_DATA_DIR", "data"))
OBLIQA_DIR = DATA_DIR / "obliqa"
CACHE_DIR = DATA_DIR / "cache"
RESULTS_DIR = Path(os.environ.get("HRAG_RESULTS_DIR", "results"))
FUSION_CONFIG = Path("configs/fusion.json")

DEFAULT_DSN = os.environ.get("RAG_DSN", "postgresql://rag:rag@localhost:5432/rag")

# Number of candidates each channel returns before fusion, and size of the
# ranked lists that are evaluated.
DEFAULT_POOL = 100
EVAL_DEPTH = 100


@dataclass(frozen=True)
class HnswParams:
    """Same HNSW settings for Chroma and pgvector, so the two engines are comparable."""

    m: int = 16
    ef_construction: int = 64
    ef_search: int = 100


@dataclass
class FusionParams:
    """Weighted Reciprocal Rank Fusion: score(d) = sum_c w_c / (k + rank_c(d))."""

    rrf_k: int = 60
    pool: int = DEFAULT_POOL
    weights: dict[str, float] = field(
        default_factory=lambda: {"lexical": 1.0, "dense": 1.0, "ref": 1.0}
    )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "FusionParams":
        return cls(rrf_k=int(d["rrf_k"]), pool=int(d["pool"]), weights=dict(d["weights"]))
