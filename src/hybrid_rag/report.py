"""Markdown reports from the JSON files written by the other steps."""

from __future__ import annotations

import json
from pathlib import Path

from .config import RESULTS_DIR
from .datasets import DATASETS


def _pct(x: float) -> str:
    return f"{100 * x:.1f}"


def _load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _quality_table(ev: dict) -> list[str]:
    lines = [
        "| System | Recall@10 [95% CI] | nDCG@10 [95% CI] | MAP@10 | MRR@10 | Hit@1 | Recall@100 |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, m in ev["summary"].items():
        r, n = m["recall@10"], m["ndcg@10"]
        lines.append(
            f"| {name} | {_pct(r['mean'])} [{_pct(r['ci95'][0])}, {_pct(r['ci95'][1])}] | "
            f"{_pct(n['mean'])} [{_pct(n['ci95'][0])}, {_pct(n['ci95'][1])}] | "
            + " | ".join(_pct(m[k]["mean"]) for k in ("map@10", "mrr@10", "hit@1", "recall@100"))
            + " |"
        )
    return lines


def write_report(dataset: str, encoder: str) -> str:
    spec = DATASETS[dataset]
    base = RESULTS_DIR / dataset / encoder
    build = _load(base / "build.json")
    sb = _load(base / "systems.json")
    lines = [f"# {spec.description} — encoder `{encoder}`", ""]
    cfg = None
    for split in spec.report_splits:
        ev = _load(base / split / "metrics.json")
        if not ev:
            continue
        cfg = ev["fusion_config"]
        ov = ev["lexical_overlap"]
        lines += [
            f"## Retrieval quality, split `{split}` ({ev['queries']} questions)",
            "",
            f"Questions have {ov.get('mean_question_terms', float('nan')):.1f} content words on average, "
            f"{ov.get('mean_shared_terms', float('nan')):.1f} of which appear in the relevant passage "
            f"(share: mean {ov['mean']:.2f}, median {ov['median']:.2f}; "
            f"{_pct(ov['share_full_overlap'])}% of questions have every content word in it).",
            "",
            *_quality_table(ev),
            "",
            "Paired comparisons (two-sided randomization test, Holm-corrected):",
            "",
            "| A | B | Metric | A − B (points) | p (Holm) |",
            "|---|---|---|---|---|",
        ]
        for t in ev["significance"]:
            lines.append(f"| {t['a']} | {t['b']} | {t['metric']} | {100 * t['diff']:+.1f} | {t['p_holm']:.4f} |")
        show = ["BM25 (Python)", "Dense exact (NumPy)", "Hybrid Python, tuned", "Hybrid PostgreSQL OR, tuned"]
        lines += ["", "Recall@10 by question type:", "", "| Group | n | " + " | ".join(show) + " |", "|---|---|" + "---|" * len(show)]
        for g, row in ev["breakdown_recall@10"].items():
            lines.append(f"| {g} | {row['n']} | " + " | ".join(_pct(row[s]) for s in show) + " |")
        lines.append("")
    if spec.published:
        lines += [
            f"Published reference points ({spec.published_note}): "
            + "; ".join(f"{k} " + ", ".join(f"{m} {v}" for m, v in d.items()) for k, d in spec.published.items())
            + ". Our implementations differ (tokenizer, BM25 library, passage text), so compare orders of magnitude.",
            "",
        ]
    if cfg:
        lines += [
            f"## Fusion settings (chosen on `{cfg['selected_on']}`, then frozen)",
            "",
            f"- PostgreSQL lexical variant: `{cfg['pg_lexical_variant']}` (Recall@10 of each variant alone on "
            f"`{cfg['selected_on']}`: " + ", ".join(f"{k} {_pct(v['recall@10'])}" for k, v in cfg["pg_lexical_variants_tune"].items()) + ")",
            f"- Python: `{json.dumps(cfg['python']['params'])}`",
            f"- PostgreSQL: `{json.dumps(cfg['postgres']['params'])}`",
            "",
        ]
    if build:
        p, g = build["python"], build["postgres"]
        lines += [
            f"## Build ({build['passages']:,} passages)",
            "",
            "| | Python (Chroma + rank_bm25) | PostgreSQL (pgvector + FTS) |",
            "|---|---|---|",
            f"| Load / ingest | Chroma {p['chroma_ingest_s']:.1f} s | COPY {g['copy_s']:.1f} s |",
            f"| Indexes | BM25 {p['bm25_build_s']:.1f} s | HNSW {g['index_hnsw_s']:.1f} s, GIN {g['index_fts_s']:.1f} s |",
            f"| Size | process RAM +{p['process_rss_delta_mb']:.0f} MB | table {g['table_size_mb']:.0f} MB, "
            f"HNSW {g['hnsw_size_mb']:.0f} MB, GIN {g['gin_size_mb']:.0f} MB |",
            "",
        ]
    if sb:
        py, pgo, pga, m = sb["python_hybrid"], sb["postgres_hybrid_or"], sb["postgres_hybrid_and"], sb["machine"]
        lines += [
            f"## Latency ({sb['queries']} questions of `{sb['split']}` after {sb['warmup']} warm-up, one client, "
            f"{m['cpus']} vCPU, {m['ram_gb']} GB, Python {m['python']})",
            "",
            "| | P50 ms | P95 ms |",
            "|---|---|---|",
            f"| Query encoding (`{encoder}`, same for both) | {sb['query_encoding_ms']['p50']:.1f} | {sb['query_encoding_ms']['p95']:.1f} |",
            f"| Python hybrid search | {py['total_ms']['p50']:.1f} | {py['total_ms']['p95']:.1f} |",
            f"|   of which BM25 (rank_bm25) | {py['lexical_ms']['p50']:.1f} | {py['lexical_ms']['p95']:.1f} |",
            f"|   of which Chroma HNSW | {py['dense_ms']['p50']:.1f} | {py['dense_ms']['p95']:.1f} |",
            f"| PostgreSQL hybrid (OR), one SQL statement | {pgo['total_ms']['p50']:.1f} | {pgo['total_ms']['p95']:.1f} |",
            f"| PostgreSQL hybrid (AND), one SQL statement | {pga['total_ms']['p50']:.1f} | {pga['total_ms']['p95']:.1f} |",
            "",
            f"- Same top 10 as the offline fusion used for the quality tables: Python {_pct(sb['python_parity_top10'])}%, "
            f"PostgreSQL OR {_pct(pgo['parity_top10'])}%, AND {_pct(pga['parity_top10'])}%.",
            f"- HNSW Recall@10 against exact search (m={sb['hnsw_params']['m']}, ef_construction="
            f"{sb['hnsw_params']['ef_construction']}, ef_search={sb['hnsw_params']['ef_search']}): "
            f"Chroma {_pct(sb['hnsw_recall@10_vs_exact']['chroma'])}%, pgvector {_pct(sb['hnsw_recall@10_vs_exact']['pgvector'])}%.",
            f"- Cold start: Python reopens Chroma in {sb['python_cold_start']['chroma_open_s']:.1f} s and rebuilds BM25 in "
            f"{sb['python_cold_start']['bm25_build_s']:.1f} s; PostgreSQL connects in {pgo['connect_ms']:.0f} ms.",
            f"- Query plan of one hybrid query: `explain_hybrid_or.txt`.",
            "",
        ]
    text = "\n".join(lines)
    (base / "REPORT.md").write_text(text)
    return text


def write_summary() -> str:
    """One table across every (dataset, encoder) pair with results, main split only."""
    rows = []
    for spec in DATASETS.values():
        for enc_dir in sorted((RESULTS_DIR / spec.name).glob("*")) if (RESULTS_DIR / spec.name).exists() else []:
            for split in spec.report_splits:
                ev = _load(enc_dir / split / "metrics.json")
                if not ev:
                    continue
                s = ev["summary"]
                pg_or = next(k for k in s if k.startswith("FTS OR"))
                sb = _load(enc_dir / "systems.json")
                lat = (
                    f"{sb['python_hybrid']['total_ms']['p50']:.0f} / {sb['postgres_hybrid_or']['total_ms']['p50']:.0f}"
                    if sb and split == spec.systems_split
                    else ""
                )
                r = lambda k: _pct(s[k]["recall@10"]["mean"])
                rows.append(
                    f"| {spec.name} | {split} ({ev['queries']}) | {enc_dir.name} | "
                    f"{ev['lexical_overlap'].get('mean_shared_terms', float('nan')):.1f} / {ev['lexical_overlap'].get('mean_question_terms', float('nan')):.1f} | "
                    f"{r('BM25 (Python)')} | {r(pg_or)} | {r('Dense exact (NumPy)')} | "
                    f"{r('Hybrid Python, tuned')} | {r('Hybrid PostgreSQL OR, tuned')} | {lat} |"
                )
    text = "\n".join(
        [
            "# Summary across benchmarks",
            "",
            "Recall@10 in %, fusion tuned on each benchmark's tuning split. Shared words = content words "
            "(stemmed, stop words removed) of the question found in its relevant passage, out of the question's total. Latency = P50 ms of a hybrid search "
            "(Python / PostgreSQL), query encoding excluded.",
            "",
            "| Dataset | Split (questions) | Encoder | Shared words | BM25 | PG full-text OR | Dense | Hybrid Python | Hybrid PostgreSQL | Latency P50 Py / PG |",
            "|---|---|---|---|---|---|---|---|---|---|",
            *rows,
            "",
            "Details: `results/<dataset>/<encoder>/REPORT.md`.",
            "",
        ]
    )
    (RESULTS_DIR / "SUMMARY.md").write_text(text)
    return text
