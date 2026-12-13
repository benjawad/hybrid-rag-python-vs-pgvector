"""Benchmarks the experiments can run on."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from . import clapnq, data
from .data import Corpus, Query


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    description: str
    tune_split: str  # fusion settings are chosen here
    report_splits: tuple[str, ...]  # scored once with frozen settings; the first is the main one
    systems_split: str  # latency sample is drawn from here (needs >= 550 questions)
    has_refs: bool  # questions cite rule numbers -> rule-reference channel is meaningful
    download: Callable[[], object]
    load_corpus: Callable[[], Corpus]
    load_queries: Callable[[str, Corpus], tuple[list[Query], dict]]
    # Published reference points: system -> {metric: value in %} on the main report split.
    published: dict[str, dict[str, float]]
    published_note: str


DATASETS = {
    "obliqa": DatasetSpec(
        name="obliqa",
        description="ObliQA: synthetic (GPT-4) questions on ADGM financial regulations",
        tune_split="dev",
        report_splits=("test",),
        systems_split="test",
        has_refs=True,
        download=data.download_obliqa,
        load_corpus=data.load_corpus,
        load_queries=data.load_queries,
        published={
            "BM25": {"recall@10": 76.1, "map@10": 62.4},
            "SPLADEv2": {"recall@10": 75.7, "map@10": 60.4},
            "ColBERTv2": {"recall@10": 77.7, "map@10": 63.0},
            "NV-Embed-v2": {"recall@10": 78.3, "map@10": 63.5},
            "BGE-EN-ICL (5-shot)": {"recall@10": 79.3, "map@10": 64.4},
        },
        published_note="Gokhan et al. (2024), arXiv:2409.05677, test split",
    ),
    "clapnq": DatasetSpec(
        name="clapnq",
        description="CLAPnq: natural Google search questions (Natural Questions) over Wikipedia passages",
        tune_split="tune",
        report_splits=("dev", "heldout"),
        systems_split="heldout",
        has_refs=False,
        download=clapnq.download,
        load_corpus=clapnq.load_corpus,
        load_queries=clapnq.load_queries,
        published={
            "BM25": {"ndcg@10": 40, "recall@10": 67},
            "all-MiniLM-L6-v2": {"ndcg@10": 53, "recall@10": 79},
            "BGE-base": {"ndcg@10": 61, "recall@10": 85},
            "E5-base-v2": {"ndcg@10": 64, "recall@10": 87},
        },
        published_note="Rosenthal et al. (2025), TACL / arXiv:2404.02103, answerable dev questions",
    ),
}
