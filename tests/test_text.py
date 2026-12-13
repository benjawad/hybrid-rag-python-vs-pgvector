from hybrid_rag.text import analyze, doc_hints, passage_ref_key, query_refs


def test_analyze_matches_postgres_english():
    # Expected values from: SELECT to_tsvector('english', ...) on PostgreSQL 16.
    assert analyze("The Authorised Persons are reporting under Rule 4.15.12") == [
        "authoris", "person", "report", "rule", "4.15.12",
    ]


def test_passage_ref_key():
    assert passage_ref_key("6.2.1.Guidance.1.") == "6.2.1"
    assert passage_ref_key("3.3.7A") == "3.3.7a"
    assert passage_ref_key("3.3.7A.(1)") == "3.3.7a"
    assert passage_ref_key("35)") is None
    assert passage_ref_key("Part 2.Chapter 1") is None


def test_query_refs():
    assert query_refs("as per Rule 6.2.1(c), what applies?") == ["6.2.1"]
    assert query_refs("Under COBS Rule 3.3.7A, must we...") == ["3.3.7a", "3.3.7"]
    assert query_refs("Rule 4.15.12 and 4.15.12 again") == ["4.15.12"]
    assert query_refs("no number here, version 2") == []


def test_doc_hints_case_sensitive():
    codes = {"COBS": [1], "GEN": [3]}
    assert doc_hints("Under COBS Rule 3.1.1", codes) == [1]
    assert doc_hints("in general terms", codes) == []
