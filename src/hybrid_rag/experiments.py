"""Experiment steps for one (dataset, encoder) pair: channel runs, tuning,
evaluation, latency and ANN recall.

Channel ranked lists are computed once per question and cached; fused systems
are then scored offline with fusion.rrf. The ``systems`` step checks on a sample
that the end-to-end searches (Chroma+BM25 in Python, one SQL query in
PostgreSQL) return the same top 10 as this offline fusion, so the offline
numbers are the numbers of the real systems.
"""

from __future__ import annotations

import gzip
import itertools
import json
import pickle
import platform
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psutil

from .config import CACHE_DIR, DATA_DIR, DEFAULT_DSN, EVAL_DEPTH, RESULTS_DIR, FusionParams, HnswParams
from .data import Corpus, Query
from .datasets import DATASETS, DatasetSpec
from .encoders import cached_encode, load_encoder
from .fusion import rrf
from .metrics import METRICS, evaluate_run, mean
from .pg_backend import PgHybridRetriever
from .python_backend import PythonHybridRetriever
from .stats import bootstrap_ci, holm, paired_randomization
from .text import analyze, query_refs

# PostgreSQL lexical variants: (tsquery mode, rank function, normalization).
# Normalization 1 divides the rank by 1 + log(document length), 2 by the length.
PG_LEXICAL_VARIANTS = {
    "and-cd": ("and", "ts_rank_cd", 0),
    "or-cd": ("or", "ts_rank_cd", 0),
    "or-cd-len": ("or", "ts_rank_cd", 1),
    "or-rank-len": ("or", "ts_rank", 1),
    "or-cd-len2": ("or", "ts_rank_cd", 2),
    "or-rank-len2": ("or", "ts_rank", 2),
}


@dataclass
class Workspace:
    spec: DatasetSpec
    corpus: Corpus
    encoder_name: str
    corpus_emb: np.ndarray

    @classmethod
    def load(cls, dataset: str, encoder_name: str) -> "Workspace":
        spec = DATASETS[dataset]
        corpus = spec.load_corpus()
        enc = load_encoder(encoder_name)
        emb = cached_encode(enc, [corpus.embed_text(p) for p in corpus.passages], False, f"{dataset}/corpus")
        ws = cls(spec, corpus, encoder_name, emb)
        ws._encoder = enc
        return ws

    # Everything a run writes is keyed by dataset and encoder.
    @property
    def results_dir(self) -> Path:
        return RESULTS_DIR / self.spec.name / self.encoder_name

    @property
    def fusion_config(self) -> Path:
        return Path("configs") / f"fusion-{self.spec.name}-{self.encoder_name}.json"

    @property
    def chroma_path(self) -> Path:
        return DATA_DIR / "chroma" / f"{self.spec.name}-{self.encoder_name}"

    @property
    def pg_schema(self) -> str:
        return f"{self.spec.name}_{self.encoder_name}".replace("-", "_")

    def queries(self, split: str) -> tuple[list[Query], np.ndarray, dict]:
        qs, stats = self.spec.load_queries(split, self.corpus)
        vecs = cached_encode(self._encoder, [q.text for q in qs], True, f"{self.spec.name}/{split}")
        return qs, vecs, stats

    def python_retriever(self) -> PythonHybridRetriever:
        return PythonHybridRetriever(self.corpus, self.corpus_emb, chroma_path=self.chroma_path)

    def pg_retriever(self, variant: str = "or-rank-len", dsn: str = DEFAULT_DSN) -> PgHybridRetriever:
        mode, fn, norm = PG_LEXICAL_VARIANTS[variant]
        r = PgHybridRetriever(dsn, lexical_mode=mode, rank_fn=fn, rank_norm=norm, schema=self.pg_schema)
        r.attach(self.corpus)
        return r

    # channel cache
    def _channels_path(self, split: str) -> Path:
        return CACHE_DIR / self.encoder_name / self.spec.name / f"channels-{split}.pkl.gz"

    def load_channels(self, split: str) -> dict[str, dict[str, list[str]]]:
        path = self._channels_path(split)
        if not path.exists():
            return {}
        with gzip.open(path, "rb") as f:
            return pickle.load(f)

    def save_channels(self, split: str, runs: dict) -> None:
        path = self._channels_path(split)
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wb") as f:
            pickle.dump(runs, f)


# --- channel runs -------------------------------------------------------------------

def run_python_channels(ws: Workspace, split: str, pool: int = 100) -> dict:
    qs, vecs, _ = ws.queries(split)
    py = ws.python_retriever()
    if (ws.chroma_path / "chroma.sqlite3").exists():
        py.open()
    else:
        py.build()
    runs = {"py:lexical": {}, "py:dense_hnsw": {}, "py:dense_exact": {}, "ref": {}}
    for q, v in zip(qs, vecs):
        runs["py:lexical"][q.qid] = py.lexical(q.text, pool)
        runs["py:dense_hnsw"][q.qid] = py.dense(v, pool)
        runs["py:dense_exact"][q.qid] = py.dense_exact(v, pool)
        runs["ref"][q.qid] = py.reference(q.text, v, pool)
    return runs


def run_pg_channels(ws: Workspace, split: str, variants: list[str], pool: int = 100, workers: int = 4, dsn: str = DEFAULT_DSN) -> dict:
    qs, vecs, _ = ws.queries(split)
    local = threading.local()

    def retriever(variant: str) -> PgHybridRetriever:
        key = f"r_{variant}"
        if not hasattr(local, key):
            setattr(local, key, ws.pg_retriever(variant, dsn))
        return getattr(local, key)

    runs: dict[str, dict[str, list[str]]] = {}
    for i, variant in enumerate(variants):
        def one(args):
            q, v = args
            lists, _ = retriever(variant).channels(q.text, v, pool)
            return q.qid, lists

        with ThreadPoolExecutor(max_workers=workers) as ex:
            for qid, lists in ex.map(one, zip(qs, vecs)):
                runs.setdefault(f"pg:lexical:{variant}", {})[qid] = lists["lexical"]
                if i == 0:
                    runs.setdefault("pg:dense_hnsw", {})[qid] = lists["dense"]
                    runs.setdefault("pg:ref", {})[qid] = lists["ref"]
    return runs


# --- systems --------------------------------------------------------------------

def fuse(channel_runs: dict, mapping: dict[str, str], params: FusionParams, qids: list[str], depth: int = EVAL_DEPTH) -> dict[str, list[str]]:
    """``mapping`` maps fusion channel names (lexical/dense/ref) to cached run names."""
    out = {}
    for qid in qids:
        lists = {c: channel_runs[run][qid][: params.pool] for c, run in mapping.items()}
        out[qid] = [pid for pid, _ in rrf(lists, params.weights, params.rrf_k, depth)]
    return out


PY_MAP = {"lexical": "py:lexical", "dense": "py:dense_hnsw", "ref": "ref"}


def pg_map(variant: str) -> dict[str, str]:
    return {"lexical": f"pg:lexical:{variant}", "dense": "pg:dense_hnsw", "ref": "pg:ref"}


def _qrels(qs: list[Query]) -> dict[str, frozenset[str]]:
    return {q.qid: q.relevant for q in qs}


# --- tuning ------------------------------------------------------------------------

def grid(has_refs: bool) -> dict[str, list]:
    return {
        "rrf_k": [10, 30, 60, 100],
        "pool": [50, 100],
        "w_dense": [0.25, 0.5, 1.0, 2.0, 4.0],
        "w_ref": [0.0, 0.5, 1.0, 2.0] if has_refs else [0.0],
    }


def tune(ws: Workspace) -> dict:
    split = ws.spec.tune_split
    runs = ws.load_channels(split)
    qs, _, _ = ws.queries(split)
    qrels, qids = _qrels(qs), [q.qid for q in qs]
    g = grid(ws.spec.has_refs)

    def search(mapping: dict[str, str]) -> tuple[FusionParams, dict, list]:
        trials = []
        for k, pool, wd, wr in itertools.product(*g.values()):
            p = FusionParams(rrf_k=k, pool=pool, weights={"lexical": 1.0, "dense": wd, "ref": wr})
            pq = evaluate_run(fuse(runs, mapping, p, qids, depth=10), qrels)
            trials.append((mean(pq, "recall@10"), mean(pq, "ndcg@10"), p))
        trials.sort(key=lambda t: (-t[0], -t[1], t[2].rrf_k))
        best = trials[0]
        return best[2], {"recall@10": best[0], "ndcg@10": best[1]}, [
            {"recall@10": r, "ndcg@10": n, **p.to_dict()} for r, n, p in trials
        ]

    lex_scores = {}
    for v in PG_LEXICAL_VARIANTS:
        if f"pg:lexical:{v}" in runs:
            pq = evaluate_run(runs[f"pg:lexical:{v}"], qrels)
            lex_scores[v] = {"recall@10": mean(pq, "recall@10"), "ndcg@10": mean(pq, "ndcg@10")}
    or_variants = {v: s for v, s in lex_scores.items() if v.startswith("or")}
    best_or = max(or_variants, key=lambda v: (or_variants[v]["recall@10"], or_variants[v]["ndcg@10"]))

    py_best, py_tune, py_trials = search(PY_MAP)
    pg_best, pg_tune, pg_trials = search(pg_map(best_or))
    cfg = {
        "dataset": ws.spec.name,
        "encoder": ws.encoder_name,
        "selected_on": split,
        "criterion": "recall@10 (ties: ndcg@10, then smaller rrf_k)",
        "pg_lexical_variant": best_or,
        "pg_lexical_variants_tune": lex_scores,
        "python": {"params": py_best.to_dict(), "tune": py_tune},
        "postgres": {"params": pg_best.to_dict(), "tune": pg_tune},
        "grid": g,
    }
    ws.fusion_config.parent.mkdir(parents=True, exist_ok=True)
    ws.fusion_config.write_text(json.dumps(cfg, indent=2))
    out = ws.results_dir / split
    out.mkdir(parents=True, exist_ok=True)
    (out / "tuning_trials.json").write_text(json.dumps({"python": py_trials, "postgres": pg_trials}, indent=1))
    return cfg


# --- evaluation ---------------------------------------------------------------

def systems(cfg: dict, has_refs: bool) -> dict[str, tuple[str, object]]:
    """name -> ("run", cached run name) or ("fuse", (mapping, params))."""
    v = cfg["pg_lexical_variant"]
    py_p = FusionParams.from_dict(cfg["python"]["params"])
    pg_p = FusionParams.from_dict(cfg["postgres"]["params"])
    default = FusionParams(weights={"lexical": 1.0, "dense": 1.0, "ref": 1.0 if has_refs else 0.0})

    def drop(p: FusionParams, *chans: str) -> FusionParams:
        return FusionParams(p.rrf_k, p.pool, {c: (0.0 if c in chans else w) for c, w in p.weights.items()})

    out = {
        "BM25 (Python)": ("run", "py:lexical"),
        "FTS AND (PostgreSQL)": ("run", "pg:lexical:and-cd"),
        f"FTS OR (PostgreSQL, {v})": ("run", f"pg:lexical:{v}"),
        "Dense exact (NumPy)": ("run", "py:dense_exact"),
        "Dense HNSW (Chroma)": ("run", "py:dense_hnsw"),
        "Dense HNSW (pgvector)": ("run", "pg:dense_hnsw"),
        "Hybrid Python, RRF defaults": ("fuse", (PY_MAP, default)),
        "Hybrid Python, tuned": ("fuse", (PY_MAP, py_p)),
        "Hybrid PostgreSQL AND, tuned": ("fuse", (pg_map("and-cd"), pg_p)),
        "Hybrid PostgreSQL OR, RRF defaults": ("fuse", (pg_map(v), default)),
        "Hybrid PostgreSQL OR, tuned": ("fuse", (pg_map(v), pg_p)),
    }
    if has_refs:
        out["Ablation Python: no ref channel"] = ("fuse", (PY_MAP, drop(py_p, "ref")))
    out["Ablation Python: no dense channel"] = ("fuse", (PY_MAP, drop(py_p, "dense")))
    out["Ablation Python: no lexical channel"] = ("fuse", (PY_MAP, drop(py_p, "lexical")))
    return out


def comparisons(v: str, has_refs: bool) -> list[tuple[str, str]]:
    out = [
        ("Hybrid Python, tuned", "BM25 (Python)"),
        ("Hybrid Python, tuned", "Dense exact (NumPy)"),
        ("Hybrid PostgreSQL OR, tuned", f"FTS OR (PostgreSQL, {v})"),
        ("Hybrid Python, tuned", "Hybrid PostgreSQL OR, tuned"),
        ("Hybrid PostgreSQL OR, tuned", "Hybrid PostgreSQL AND, tuned"),
        ("Hybrid Python, tuned", "Ablation Python: no dense channel"),
        ("BM25 (Python)", "Dense exact (NumPy)"),
    ]
    if has_refs:
        out.append(("Hybrid Python, tuned", "Ablation Python: no ref channel"))
    return out


def term_overlap(corpus: Corpus, q: Query) -> tuple[int, int]:
    """(terms shared with the relevant passages, terms in the question), counting
    distinct analysed terms (stop words removed, stemmed)."""
    qt = set(analyze(q.text))
    pt: set[str] = set()
    for pid in q.relevant:
        pt.update(analyze(corpus.index_text(corpus.by_id[pid])))
    return len(qt & pt), len(qt)


def lexical_overlap(corpus: Corpus, q: Query) -> float:
    """Share of the question's analysed terms (stop words removed, stemmed) that
    occur in its relevant passages."""
    shared, total = term_overlap(corpus, q)
    return shared / total if total else 0.0


def evaluate(ws: Workspace, split: str, n_boot: int = 10_000) -> dict:
    cfg = json.loads(ws.fusion_config.read_text())
    runs = ws.load_channels(split)
    qs, _, qstats = ws.queries(split)
    qrels, qids = _qrels(qs), [q.qid for q in qs]
    out_dir = ws.results_dir / split
    (out_dir / "runs").mkdir(parents=True, exist_ok=True)
    has_refs = ws.spec.has_refs

    per_system: dict[str, dict[str, dict[str, float]]] = {}
    for name, (kind, spec) in systems(cfg, has_refs).items():
        if kind == "run":
            ranked = {qid: runs[spec][qid] for qid in qids}
        else:
            mapping, params = spec
            ranked = fuse(runs, mapping, params, qids)
        per_system[name] = evaluate_run(ranked, qrels)
        _write_trec(out_dir / "runs" / f"{_slug(name)}.trec.gz", ranked, name, depth=10)

    summary = {}
    for name, pq in per_system.items():
        summary[name] = {}
        for m in METRICS:
            vals = [pq[q][m] for q in qids]
            lo, hi = bootstrap_ci(vals, n_boot)
            summary[name][m] = {"mean": float(np.mean(vals)), "ci95": [lo, hi]}

    tests = []
    for a, b in comparisons(cfg["pg_lexical_variant"], has_refs):
        for m in ("recall@10", "ndcg@10"):
            d, p = paired_randomization([per_system[a][q][m] for q in qids], [per_system[b][q][m] for q in qids], n_boot)
            tests.append({"a": a, "b": b, "metric": m, "diff": d, "p": p})
    for t, adj in zip(tests, holm([t["p"] for t in tests])):
        t["p_holm"] = adj

    counts = {q.qid: term_overlap(ws.corpus, q) for q in qs}
    overlap = {qid: (a / b if b else 0.0) for qid, (a, b) in counts.items()}
    cuts = np.quantile(list(overlap.values()), [1 / 3, 2 / 3])
    groups = {
        "1 relevant passage": [q.qid for q in qs if len(q.relevant) == 1],
        "2+ relevant passages": [q.qid for q in qs if len(q.relevant) > 1],
        f"low word overlap (< {cuts[0]:.2f})": [i for i in qids if overlap[i] < cuts[0]],
        "medium word overlap": [i for i in qids if cuts[0] <= overlap[i] < cuts[1]],
        f"high word overlap (>= {cuts[1]:.2f})": [i for i in qids if overlap[i] >= cuts[1]],
    }
    if has_refs:
        groups["cites a rule number"] = [q.qid for q in qs if query_refs(q.text)]
        groups["no rule number"] = [q.qid for q in qs if not query_refs(q.text)]
    breakdown = {
        g: {"n": len(ids), **{s: float(np.mean([per_system[s][q]["recall@10"] for q in ids])) for s in per_system}}
        for g, ids in groups.items()
        if ids
    }
    ov = np.array(list(overlap.values()))

    result = {
        "dataset": ws.spec.name,
        "split": split,
        "queries": len(qs),
        "qrels_mapping": qstats,
        "encoder": ws.encoder_name,
        "fusion_config": cfg,
        "lexical_overlap": {
            "mean": float(ov.mean()),
            "median": float(np.median(ov)),
            "share_full_overlap": float((ov >= 0.999).mean()),
            "mean_question_terms": float(np.mean([b for _, b in counts.values()])),
            "mean_shared_terms": float(np.mean([a for a, _ in counts.values()])),
            "definition": "share of the question's stemmed non-stop-word terms found in its relevant passages",
        },
        "summary": summary,
        "significance": tests,
        "breakdown_recall@10": breakdown,
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    with gzip.open(out_dir / "per_query.csv.gz", "wt") as f:
        f.write("system,qid,lexical_overlap," + ",".join(METRICS) + "\n")
        for name, pq in per_system.items():
            for qid in qids:
                f.write(f"\"{name}\",{qid},{overlap[qid]:.3f}," + ",".join(f"{pq[qid][m]:.4f}" for m in METRICS) + "\n")
    return result


def _slug(name: str) -> str:
    s = "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_")
    while "__" in s:
        s = s.replace("__", "_")
    return s


def _write_trec(path: Path, ranked: dict[str, list[str]], tag: str, depth: int) -> None:
    with gzip.open(path, "wt") as f:
        for qid, ids in ranked.items():
            for i, pid in enumerate(ids[:depth], start=1):
                f.write(f"{qid} Q0 {pid} {i} {1.0 / i:.4f} {_slug(tag)}\n")


# --- latency, parity, ANN recall, cold start --------------------------------------------

def _pct(xs: list[float]) -> dict[str, float]:
    a = np.asarray(xs)
    return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "mean": float(a.mean())}


def systems_bench(ws: Workspace, n: int = 500, warmup: int = 50, seed: int = 0, dsn: str = DEFAULT_DSN) -> dict:
    import time

    cfg = json.loads(ws.fusion_config.read_text())
    split = ws.spec.systems_split
    runs = ws.load_channels(split)
    qs, vecs, _ = ws.queries(split)
    rng = random.Random(seed)
    sample = rng.sample(range(len(qs)), min(n + warmup, len(qs)))
    n = len(sample) - warmup
    py_p = FusionParams.from_dict(cfg["python"]["params"])
    pg_p = FusionParams.from_dict(cfg["postgres"]["params"])
    v = cfg["pg_lexical_variant"]

    out: dict = {"machine": _machine(), "split": split, "queries": n, "warmup": warmup, "passages": len(ws.corpus.passages)}

    t = []
    for i in sample[warmup:]:
        t0 = time.perf_counter()
        ws._encoder.encode([qs[i].text], is_query=True)
        t.append((time.perf_counter() - t0) * 1000)
    out["query_encoding_ms"] = _pct(t)

    py = ws.python_retriever()
    ram0 = psutil.Process().memory_info().rss / 2**20
    out["python_cold_start"] = py.open()
    out["python_cold_start"]["ram_after_open_mb"] = psutil.Process().memory_info().rss / 2**20 - ram0
    timings, agree = [], 0
    for j, i in enumerate(sample):
        fused, tm = py.search(qs[i].text, vecs[i], py_p, depth=10)
        if j >= warmup:
            timings.append(tm)
            offline = fuse(runs, PY_MAP, py_p, [qs[i].qid], depth=10)[qs[i].qid]
            agree += [pid for pid, _ in fused] == offline
    out["python_hybrid"] = {k: _pct([x[k] for x in timings]) for k in timings[0]}
    out["python_parity_top10"] = agree / n
    del py

    for mode_name, variant in (("postgres_hybrid_or", v), ("postgres_hybrid_and", "and-cd")):
        t0 = time.perf_counter()
        pg = ws.pg_retriever(variant, dsn)
        connect_ms = (time.perf_counter() - t0) * 1000
        timings, agree = [], 0
        for j, i in enumerate(sample):
            fused, tm = pg.search(qs[i].text, vecs[i], pg_p, depth=10)
            if j >= warmup:
                timings.append(tm["total_ms"])
                offline = fuse(runs, pg_map(variant), pg_p, [qs[i].qid], depth=10)[qs[i].qid]
                agree += [pid for pid, _ in fused] == offline
        out[mode_name] = {"total_ms": _pct(timings), "connect_ms": connect_ms, "parity_top10": agree / n}
        if mode_name == "postgres_hybrid_or":
            i = sample[warmup]
            ws.results_dir.mkdir(parents=True, exist_ok=True)
            (ws.results_dir / "explain_hybrid_or.txt").write_text(
                f"-- question {qs[i].qid}\n" + pg.explain(qs[i].text, vecs[i], pg_p)
            )
        pg.close()

    pg = ws.pg_retriever(v, dsn)
    rc, rp = [], []
    for i in sample[warmup:]:
        exact = set(runs["py:dense_exact"][qs[i].qid][:10])
        rc.append(len(exact & set(runs["py:dense_hnsw"][qs[i].qid][:10])) / 10)
        rp.append(len(set(pg.dense_exact(vecs[i], 10)) & set(runs["pg:dense_hnsw"][qs[i].qid][:10])) / 10)
    pg.close()
    out["hnsw_recall@10_vs_exact"] = {"chroma": float(np.mean(rc)), "pgvector": float(np.mean(rp))}
    out["hnsw_params"] = HnswParams().__dict__
    (ws.results_dir / "systems.json").write_text(json.dumps(out, indent=2))
    return out


def _machine() -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpus": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
    }
