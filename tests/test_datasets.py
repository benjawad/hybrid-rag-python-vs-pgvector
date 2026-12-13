import csv

from hybrid_rag import clapnq
from hybrid_rag.data import Query
from hybrid_rag.experiments import lexical_overlap


def _write_tsv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(header)
        w.writerows(rows)


def test_clapnq_loader(tmp_path):
    _write_tsv(tmp_path / "passages.tsv", ["id", "text", "title"], [
        ["7_300-400", "Second passage of seven.", "Seven"],
        ["7_0-299", "First passage of seven.", "Seven"],
        ["9_0-50", "Only passage of nine.", "Nine"],
    ])
    (tmp_path / "retrieval" / "dev").mkdir(parents=True)
    _write_tsv(tmp_path / "retrieval" / "dev" / "question_dev_answerable.tsv",
               ["id", "question", "doc-id-list", "answers"],
               [["1", "what is seven", "7_300-400", "a\nmulti-line answer"], ["2", "missing", "8_0-1", "x"]])
    corpus = clapnq.load_corpus(tmp_path)
    assert [p.id for p in corpus.passages] == ["7_0-299", "7_300-400", "9_0-50"]
    assert [p.ord for p in corpus.passages] == [0, 1, 0]
    assert corpus.documents[7].title == "Seven"
    qs, stats = clapnq.load_queries("dev", corpus, tmp_path)
    assert [q.qid for q in qs] == ["1"] and qs[0].relevant == {"7_300-400"}
    assert stats["unmatched"] == 1 and stats["dropped_questions"] == 1


def test_lexical_overlap(tiny_corpus):
    q = Query("q", "client money records", frozenset({"p0"}), 1)
    assert lexical_overlap(tiny_corpus, q) == 1.0
    q = Query("q", "client money laundering", frozenset({"p0"}), 1)
    assert abs(lexical_overlap(tiny_corpus, q) - 2 / 3) < 1e-9
