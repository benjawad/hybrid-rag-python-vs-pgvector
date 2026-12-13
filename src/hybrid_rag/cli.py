"""Command line: ``hrag --dataset D --encoder E <step>``.

Steps, in order: prepare, build, channels, tune, evaluate, systems, report.
``hrag summary`` then compares every (dataset, encoder) pair that has results.
"""

from __future__ import annotations

import argparse
import json
import time

from .config import DEFAULT_DSN
from .datasets import DATASETS
from .encoders import ENCODERS


def _ws(args):
    from .experiments import Workspace

    return Workspace.load(args.dataset, args.encoder)


def cmd_prepare(args) -> None:
    spec = DATASETS[args.dataset]
    spec.download()
    ws = _ws(args)
    for split in (spec.tune_split, *spec.report_splits):
        _, _, stats = ws.queries(split)
        print(split, stats)
    print("corpus", len(ws.corpus.passages), "passages", ws.corpus_emb.shape)


def cmd_build(args) -> None:
    from .python_backend import rss_mb

    ws = _ws(args)
    out = {"dataset": args.dataset, "encoder": args.encoder, "passages": len(ws.corpus.passages)}
    r0 = rss_mb()
    out["python"] = ws.python_retriever().build()
    out["python"]["process_rss_delta_mb"] = rss_mb() - r0
    pg = ws.pg_retriever(dsn=args.dsn)
    out["postgres"] = pg.build(ws.corpus, ws.corpus_emb)
    out["postgres"]["server_version"] = pg.conn.execute("SHOW server_version").fetchone()[0]
    out["postgres"]["pgvector"] = pg.conn.execute("SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()[0]
    pg.close()
    ws.results_dir.mkdir(parents=True, exist_ok=True)
    (ws.results_dir / "build.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def cmd_channels(args) -> None:
    from .experiments import run_pg_channels, run_python_channels

    ws = _ws(args)
    spec = DATASETS[args.dataset]
    for split in args.splits or (spec.tune_split, *spec.report_splits):
        runs = ws.load_channels(split)
        if not args.skip_python:
            t0 = time.time()
            runs.update(run_python_channels(ws, split))
            print(split, "python channels", round(time.time() - t0), "s", flush=True)
        t0 = time.time()
        runs.update(run_pg_channels(ws, split, args.pg_variants, workers=args.workers, dsn=args.dsn))
        print(split, "postgres channels", round(time.time() - t0), "s", flush=True)
        ws.save_channels(split, runs)


def cmd_tune(args) -> None:
    from .experiments import tune

    cfg = tune(_ws(args))
    print(json.dumps({k: cfg[k] for k in ("pg_lexical_variant", "pg_lexical_variants_tune", "python", "postgres")}, indent=2))


def cmd_evaluate(args) -> None:
    from .experiments import evaluate

    ws = _ws(args)
    for split in DATASETS[args.dataset].report_splits:
        res = evaluate(ws, split, n_boot=args.n_boot)
        print(f"== {args.dataset} / {args.encoder} / {split}: {res['queries']} questions, "
              f"{res['lexical_overlap']['mean_shared_terms']:.1f} of {res['lexical_overlap']['mean_question_terms']:.1f} question words in the relevant passage")
        for name, m in res["summary"].items():
            print(f"{name:45s} R@10 {m['recall@10']['mean']:.3f}  nDCG@10 {m['ndcg@10']['mean']:.3f}  MAP@10 {m['map@10']['mean']:.3f}")


def cmd_systems(args) -> None:
    from .experiments import systems_bench

    print(json.dumps(systems_bench(_ws(args), n=args.n, dsn=args.dsn), indent=2))


def cmd_report(args) -> None:
    from .report import write_report

    print(write_report(args.dataset, args.encoder))


def cmd_summary(args) -> None:
    from .report import write_summary

    print(write_summary())


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="hrag", description="Hybrid RAG retrieval benchmark: Python stack vs PostgreSQL")
    ap.add_argument("--dataset", default="clapnq", choices=sorted(DATASETS))
    ap.add_argument("--encoder", default="minilm-l6", choices=sorted(ENCODERS))
    ap.add_argument("--dsn", default=DEFAULT_DSN)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare", help="download the dataset at its pinned commit and encode passages and questions")
    sub.add_parser("build", help="build Chroma+BM25 and the PostgreSQL tables and indexes")
    c = sub.add_parser("channels", help="run every retrieval channel on the tuning and report splits")
    c.add_argument("--splits", nargs="+", default=None)
    c.add_argument("--workers", type=int, default=4)
    c.add_argument("--pg-variants", nargs="+", default=None, help="PostgreSQL lexical variants (default: all)")
    c.add_argument("--skip-python", action="store_true")
    sub.add_parser("tune", help="choose fusion settings on the tuning split")
    e = sub.add_parser("evaluate", help="score all systems on the report splits")
    e.add_argument("--n-boot", type=int, default=10_000)
    s = sub.add_parser("systems", help="latency, top-10 parity, HNSW recall, cold start")
    s.add_argument("-n", type=int, default=500)
    sub.add_parser("report", help="write results/<dataset>/<encoder>/REPORT.md")
    sub.add_parser("summary", help="write results/SUMMARY.md across datasets and encoders")
    args = ap.parse_args(argv)
    if args.cmd == "channels" and args.pg_variants is None:
        from .experiments import PG_LEXICAL_VARIANTS

        args.pg_variants = list(PG_LEXICAL_VARIANTS)
    globals()[f"cmd_{args.cmd}"](args)


if __name__ == "__main__":
    main()
