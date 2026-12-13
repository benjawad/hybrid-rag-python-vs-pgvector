"""Text analysis shared by the Python backend, plus rule-reference extraction.

The Python analyzer is built to stay close to PostgreSQL's ``english`` text
search configuration (same stop-word list, same Snowball English stemmer,
dotted numbers such as ``4.15.12`` kept as one token), so that the lexical
channels of the two backends index the same terms. The remaining gap (PG's
parser also keeps tokens such as ``aml/cft`` or e-mail addresses whole) is
documented in docs/METHODOLOGY.md.
"""

from __future__ import annotations

import re
from functools import lru_cache

import snowballstemmer

# PostgreSQL 16 tsearch_data/english.stop (Snowball English stop words).
ENGLISH_STOPWORDS = frozenset(
    """
    i me my myself we our ours ourselves you your yours yourself yourselves he him his
    himself she her hers herself it its itself they them their theirs themselves what which
    who whom this that these those am is are was were be been being have has had having do
    does did doing a an the and but if or because as until while of at by for with about
    against between into through during before after above below to from up down in out on
    off over under again further then once here there when where why how all any both each
    few more most other some such no nor not only own same so than too very s t can will
    just don should now
    """.split()
)

_TOKEN_RE = re.compile(r"\d+(?:\.\d+)+|[^\W_]+", re.UNICODE)
_STEMMER = snowballstemmer.stemmer("english")


@lru_cache(maxsize=200_000)
def _stem(token: str) -> str:
    return _STEMMER.stemWord(token)


def tokenize(text: str) -> list[str]:
    """Lower-cased word tokens; dotted numbers (``4.15.12``) stay whole."""
    return _TOKEN_RE.findall(text.lower())


def analyze(text: str, mode: str = "english") -> list[str]:
    """Tokens for BM25. ``english`` = stop words removed + Snowball stemming,
    ``simple`` = lower-cased tokens only (PostgreSQL's ``simple`` config)."""
    tokens = tokenize(text)
    if mode == "simple":
        return tokens
    if mode != "english":
        raise ValueError(f"unknown analyzer mode: {mode!r}")
    return [_stem(t) for t in tokens if t not in ENGLISH_STOPWORDS]


# --- Rule references -------------------------------------------------------
# Regulatory questions often cite a rule ("Rule 6.2.1(c)", "COBS Rule 22.4.2").
# Passages carry a structured identifier ("6.2.1.Guidance.1."); its leading
# dotted number is the passage's reference key. This channel plays the role
# that ISO-code matching played in the original NDT pipeline.

_QUERY_REF_RE = re.compile(r"(?<![\w.])(\d{1,3}(?:\.\d{1,3}){1,5})([A-Za-z])?(?![\d])")
_PASSAGE_KEY_RE = re.compile(r"^\s*(\d{1,3}(?:\.\d{1,3}){1,5})([A-Za-z])?(?=$|[.(\s])")


def passage_ref_key(passage_id: str) -> str | None:
    """``'6.2.1.Guidance.1.'`` -> ``'6.2.1'``, ``'3.3.7A'`` -> ``'3.3.7a'``, ``'35)'`` -> None."""
    m = _PASSAGE_KEY_RE.match(passage_id)
    if not m:
        return None
    return (m.group(1) + (m.group(2) or "")).lower()


def query_refs(query: str) -> list[str]:
    """Rule numbers cited in a question, most specific form first, no duplicates.

    ``'as per Rule 6.2.1(c)'`` -> ``['6.2.1']``; ``'Rule 3.3.7A'`` -> ``['3.3.7a', '3.3.7']``.
    """
    refs: list[str] = []
    for num, letter in _QUERY_REF_RE.findall(query):
        if letter and not _is_word_start(query, num, letter):
            refs.append((num + letter).lower())
        refs.append(num)
    return list(dict.fromkeys(refs))


def doc_hints(query: str, code_to_docs: dict[str, list[int]]) -> list[int]:
    """Documents named by their short code in the question (``'COBS Rule 22.4.2'`` -> COBS).

    Codes are matched case-sensitively as whole words because most of them
    (``GEN``, ``FEES``, ``FUNDS``) are also ordinary words in lower case.
    """
    found = {
        doc
        for code, docs in code_to_docs.items()
        if re.search(rf"(?<!\w){re.escape(code)}(?!\w)", query)
        for doc in docs
    }
    return sorted(found)


def _is_word_start(query: str, num: str, letter: str) -> bool:
    # "3.3.7A" is a reference suffix; "4.15.12 and" is not (the letter is
    # followed by more letters, i.e. it starts a word).
    idx = query.find(num + letter)
    nxt = query[idx + len(num) + 1 : idx + len(num) + 2]
    return nxt.isalpha()
