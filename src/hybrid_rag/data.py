"""ObliQA: download (pinned commit), corpus, queries and relevance judgments.

ObliQA (Gokhan et al., 2024, arXiv:2409.05677) pairs 27,869 questions with the
passages of 40 regulatory documents of Abu Dhabi Global Market (ADGM). The data
is fetched from the authors' repository at run time and is never committed
here: see docs/DATA.md for licence and attribution.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .config import OBLIQA_COMMIT, OBLIQA_DIR, OBLIQA_REPO
from .text import passage_ref_key

SPLIT_FILES = {"train": "ObliQA_train.json", "dev": "ObliQA_dev.json", "test": "ObliQA_test.json"}


@dataclass(frozen=True)
class Document:
    doc_id: int
    code: str
    title: str


@dataclass(frozen=True)
class Passage:
    id: str  # ObliQA passage UUID
    doc_id: int
    ref: str  # structured identifier, e.g. "6.2.1.Guidance.1."
    ref_key: str | None  # leading rule number, e.g. "6.2.1"
    ord: int  # position inside its document (used for context windows)
    text: str


@dataclass(frozen=True)
class Query:
    qid: str
    text: str
    relevant: frozenset[str]
    group: int  # ObliQA generation group (1 = single-passage prompt)


@dataclass
class Corpus:
    documents: dict[int, Document]
    passages: list[Passage]
    by_id: dict[str, Passage] = field(init=False)

    def __post_init__(self) -> None:
        self.by_id = {p.id: p for p in self.passages}

    def code_to_docs(self) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        for d in self.documents.values():
            if d.code:
                out.setdefault(d.code, []).append(d.doc_id)
        return out

    def index_text(self, p: Passage) -> str:
        """Text given to the lexical channels: document title, passage reference, body."""
        return f"{self.documents[p.doc_id].title}. {p.ref} {p.text}"

    def embed_text(self, p: Passage) -> str:
        """Text given to the encoder: document title and body."""
        return f"{self.documents[p.doc_id].title}. {p.text}"


# --- download ----------------------------------------------------------------

def download_obliqa(dest: Path = OBLIQA_DIR, commit: str = OBLIQA_COMMIT) -> Path:
    """Shallow-fetch the ObliQA repository at ``commit`` into ``dest`` (idempotent)."""
    dest = Path(dest)
    if (dest / SPLIT_FILES["test"]).exists():
        head = subprocess.run(
            ["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        if head == commit:
            return dest
        raise RuntimeError(f"{dest} holds ObliQA at {head or 'unknown commit'}, expected {commit}")
    dest.mkdir(parents=True, exist_ok=True)
    for cmd in (
        ["git", "init", "-q"],
        ["git", "remote", "add", "origin", OBLIQA_REPO],
        ["git", "fetch", "-q", "--depth", "1", "origin", commit],
        ["git", "-c", "advice.detachedHead=false", "checkout", "-q", "FETCH_HEAD"],
    ):
        subprocess.run(cmd, cwd=dest, check=True)
    return dest


# --- corpus ----------------------------------------------------------------------

def _parse_document_map(rtf_path: Path) -> dict[int, list[str]]:
    """Read ``scripts/DocumentMap.rtf`` (a Python-style dict saved as RTF) without eval."""
    raw = rtf_path.read_text(encoding="utf-8", errors="replace")
    text = re.sub(r"\\'([0-9a-fA-F]{2})", lambda m: bytes.fromhex(m.group(1)).decode("cp1252"), raw)
    text = re.sub(r"\\par\b|\\\n", "\n", text)
    out: dict[int, list[str]] = {}
    for m in re.finditer(r"(\d+)\s*:\s*\[(.*?)\]", text, flags=re.S):
        names = [n.strip() for n in re.findall(r'"([^"]+)"', m.group(2))]
        if names:
            out[int(m.group(1))] = names
    return out


# Rulebooks whose map entry gives only the code; names as defined in the
# ADGM Glossary (document 8 of the corpus).
_TITLE_OVERRIDES = {
    "PIN": "Prudential – Insurance Business",
    "PRU": "Prudential – Investment, Insurance Intermediation and Banking",
    "GLO": "Glossary",
}


def _doc_from_names(doc_id: int, names: list[str]) -> Document:
    # names = [file stem, short code and/or title variants...]; the code is the
    # all-caps token without spaces, the title the longest variant without
    # version suffixes such as "(VER05.181223)" or "_VER01.280922".
    code = next((n for n in names[1:] if re.fullmatch(r"[A-Z]{2,6}", n)), "")
    variants = [n for n in (names[1:] or names) if n != code] or names
    title = max(variants, key=len)
    title = re.sub(r"\s*\([A-Z]{2,6}\)\s*$", "", title)
    title = re.sub(r"[\s_]*\(?VER\d+\.\d+\)?|[\s_]+\d{6}$", "", title)
    title = _TITLE_OVERRIDES.get(code, title).replace("_", " ").strip()
    return Document(doc_id=doc_id, code=code, title=title)


def load_corpus(root: Path = OBLIQA_DIR, keep_empty: bool = False) -> Corpus:
    root = Path(root)
    names = _parse_document_map(root / "scripts" / "DocumentMap.rtf")
    documents: dict[int, Document] = {}
    passages: list[Passage] = []
    files = sorted((root / "StructuredRegulatoryDocuments").glob("*.json"), key=lambda f: int(f.stem))
    for f in files:
        rows = json.loads(f.read_text(encoding="utf-8"))
        for ord_, r in enumerate(rows):
            doc_id = int(r["DocumentID"])
            if doc_id not in documents:
                documents[doc_id] = _doc_from_names(doc_id, names.get(doc_id, [f"Document {doc_id}"]))
            text = (r["Passage"] or "").replace("\x00", "").strip()
            if not text and not keep_empty:
                continue
            ref = str(r["PassageID"]).strip()
            passages.append(Passage(r["ID"], doc_id, ref, passage_ref_key(ref), ord_, text))
    return Corpus(documents, passages)


# --- queries and qrels -------------------------------------------------------------

def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def load_queries(split: str, corpus: Corpus, root: Path = OBLIQA_DIR) -> tuple[list[Query], dict]:
    """Questions of ``split`` with their relevant passage UUIDs.

    ObliQA cites relevant passages by (DocumentID, PassageID). 17 such pairs are
    not unique in the corpus; those are resolved by matching the passage text.
    Returns the queries and a small report on how the judgments were mapped.
    """
    rows = json.loads((Path(root) / SPLIT_FILES[split]).read_text(encoding="utf-8"))
    by_key: dict[tuple[int, str], list[Passage]] = {}
    for p in corpus.passages:
        by_key.setdefault((p.doc_id, p.ref), []).append(p)

    stats = {"questions": len(rows), "judgments": 0, "by_text": 0, "unmatched": 0, "dropped_questions": 0}
    queries: list[Query] = []
    for r in rows:
        rel: set[str] = set()
        for j in r["Passages"]:
            stats["judgments"] += 1
            cands = by_key.get((int(j["DocumentID"]), str(j["PassageID"]).strip()), [])
            if len(cands) > 1:
                exact = [c for c in cands if _norm(c.text) == _norm(j["Passage"])]
                cands = exact or cands
                stats["by_text"] += 1
            if not cands:
                stats["unmatched"] += 1
            rel.update(c.id for c in cands)
        if not rel:
            stats["dropped_questions"] += 1
            continue
        queries.append(Query(r["QuestionID"], r["Question"].strip(), frozenset(rel), int(r.get("Group", 0))))
    return queries, stats
