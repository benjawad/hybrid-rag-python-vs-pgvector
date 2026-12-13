"""CLAPnq: natural Google search questions over Wikipedia passages.

CLAPnq (Rosenthal et al., 2024, arXiv:2404.02103; TACL 2025) keeps the Natural
Questions examples whose answer is a long passage. Questions are real queries
typed into Google search, so their wording is not derived from the passage,
unlike synthetic benchmarks. Released under Apache 2.0; the passages come from
Wikipedia (CC BY-SA). Downloaded at run time from the authors' repository at a
pinned commit, never committed here.

Splits used here (answerable questions, one gold passage each):
- ``dev``: the official 300 dev questions (the paper reports retrieval on them);
- ``tune``: 500 questions drawn at random (seed 0) from the official train split,
  used only to choose fusion settings (no model is trained);
- ``heldout``: the other 1,454 train questions, a larger second test set.
"""

from __future__ import annotations

import csv
import random
import re
import subprocess
import zipfile
from pathlib import Path

from .config import DATA_DIR
from .data import Corpus, Document, Passage, Query

CLAPNQ_REPO = "https://github.com/primeqa/clapnq"
CLAPNQ_COMMIT = "c508d78d8c5c2eecbf172fcf5f789004206e11fb"
CLAPNQ_DIR = DATA_DIR / "clapnq"
TUNE_SIZE = 500
_ID_RE = re.compile(r"^(\d+)_(\d+)-(\d+)$")


def download(dest: Path = CLAPNQ_DIR, commit: str = CLAPNQ_COMMIT) -> Path:
    dest = Path(dest)
    if (dest / "passages.tsv").exists():
        head = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        if head != commit:
            raise RuntimeError(f"{dest} holds CLAPnq at {head or 'unknown commit'}, expected {commit}")
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    for cmd in (
        ["git", "init", "-q"],
        ["git", "remote", "add", "origin", CLAPNQ_REPO],
        ["git", "config", "core.sparseCheckout", "true"],
        ["git", "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", commit],
    ):
        subprocess.run(cmd, cwd=dest, check=True)
    (dest / ".git" / "info" / "sparse-checkout").write_text("/retrieval/\n/LICENSE\n/README.md\n")
    subprocess.run(["git", "-c", "advice.detachedHead=false", "checkout", "-q", "FETCH_HEAD"], cwd=dest, check=True)
    with zipfile.ZipFile(dest / "retrieval" / "passages.tsv.zip") as z:
        name = next(n for n in z.namelist() if n.endswith("passages.tsv"))
        with z.open(name) as src, open(dest / "passages.tsv", "wb") as out:
            out.write(src.read())
    return dest


def load_corpus(root: Path = CLAPNQ_DIR) -> Corpus:
    csv.field_size_limit(1 << 30)
    rows = []
    with open(Path(root) / "passages.tsv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            m = _ID_RE.match(r["id"])
            if not m:
                raise ValueError(f"unexpected passage id {r['id']!r}")
            text = (r["text"] or "").strip()
            if text:
                rows.append((int(m.group(1)), int(m.group(2)), r["id"], text, (r["title"] or "").strip()))
    rows.sort()
    documents: dict[int, Document] = {}
    passages: list[Passage] = []
    ord_in_doc: dict[int, int] = {}
    for doc_id, _, pid, text, title in rows:
        documents.setdefault(doc_id, Document(doc_id, "", title))
        o = ord_in_doc.get(doc_id, 0)
        ord_in_doc[doc_id] = o + 1
        passages.append(Passage(pid, doc_id, "", None, o, text))
    return Corpus(documents, passages)


def _read_questions(path: Path) -> list[dict]:
    csv.field_size_limit(1 << 30)
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def load_queries(split: str, corpus: Corpus, root: Path = CLAPNQ_DIR) -> tuple[list[Query], dict]:
    root = Path(root) / "retrieval"
    if split == "dev":
        rows = _read_questions(root / "dev" / "question_dev_answerable.tsv")
    elif split in ("tune", "heldout"):
        rows = _read_questions(root / "train" / "question_train_answerable.tsv")
        idx = list(range(len(rows)))
        random.Random(0).shuffle(idx)
        keep = set(idx[:TUNE_SIZE]) if split == "tune" else set(idx[TUNE_SIZE:])
        rows = [r for i, r in enumerate(rows) if i in keep]
    else:
        raise ValueError(f"unknown CLAPnq split {split!r}")
    stats = {"questions": len(rows), "judgments": 0, "by_text": 0, "unmatched": 0, "dropped_questions": 0}
    queries = []
    for r in rows:
        rel = set()
        for pid in r["doc-id-list"].split(","):
            pid = pid.strip()
            stats["judgments"] += 1
            if pid in corpus.by_id:
                rel.add(pid)
            else:
                stats["unmatched"] += 1
        if not rel:
            stats["dropped_questions"] += 1
            continue
        queries.append(Query(r["id"], r["question"].strip(), frozenset(rel), 1))
    return queries, stats
