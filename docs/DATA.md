# Data

Two public datasets are used. They differ in the way that matters most for this comparison.
ObliQA questions were written by a language model from the passages: they are long (about 27
words) and copy many of the passage's own terms, about 9 content words per question, so keyword
search does very well on them. CLAPnq questions are real search queries typed by people: they
are short (about 9 words) and share only about 3 content words with the passage that answers
them, words that many other passages of the same Wikipedia page also contain. `hrag evaluate`
reports these counts for each split.

| | ObliQA | CLAPnq |
|---|---|---|
| Questions | synthetic (GPT-4) | natural (Google search queries) |
| Domain | financial regulation (ADGM) | general (English Wikipedia) |
| Passages indexed | 13,012 | 178,890 |
| Tuning questions | 2,788 (dev) | 500 (from train) |
| Reported questions | 2,786 (test) | 300 (dev) + 1,454 (rest of train) |
| Relevant passages per question | 1 or more | 1 |
| Licence | Apache-2.0 per the dataset card, texts © ADGM | Apache-2.0 |
| `--dataset` | `obliqa` | `clapnq` (default) |

## ObliQA

**ObliQA** (Gokhan et al., 2024), the dataset of the RIRAG shared task (RegNLP workshop, COLING 2025):

- 40 regulatory documents of the Abu Dhabi Global Market (ADGM) Financial Services Regulatory
  Authority (rulebooks, guidance), split by the authors into 13,732 passages, of which
  13,012 are non-empty and indexed here;
- 27,869 questions, each linked to one or more passages that answer it
  (train 22,295 / dev 2,788 / test 2,786). Only dev (tuning) and test (reporting) are used.

Questions were generated with GPT-4 from the passages and filtered with a natural language
inference model. The authors had experts check 991 of them: 86.9% of the linked passages were
judged relevant, 9.1% relevant without fully answering, 3.5% irrelevant
(`scripts/ReadME.md` in the dataset repository). Scores here inherit that noise.

Source: <https://github.com/RegNLP/ObliQADataset>, pinned at commit
`c1b2c3c04aee1f6ce75f76106ce13af672d48e02` (`OBLIQA_COMMIT` in `src/hybrid_rag/config.py`).

### Why the data is not in this repository

The dataset card on Hugging Face (`RegNLP/ObliQA`) declares the Apache-2.0 licence; the GitHub
repository has no licence file, and the underlying texts are ADGM regulations, whose website
terms reserve their rights. To stay on the safe side the repository contains only code, passage
and question identifiers, and derived results. `hrag prepare` downloads the data from the
authors' repository at the pinned commit into `data/` (git-ignored).

### Mapping to the indexed passages

- Passage id: the dataset's `ID` field (a UUID).
- Relevance judgments use `(DocumentID, PassageID)`; they are mapped to passage ids. When a
  `PassageID` occurs more than once in a document, the passage whose text matches the question's
  linked text is used (3 judgments in dev, 0 in test). No judgment is dropped.
- Document titles come from `scripts/DocumentMap.rtf`, with three titles completed from the
  ADGM Glossary (`PIN`, `PRU`, `GLO`).
- Text indexed for full-text search: `title. passage_ref passage_text`.
  Text embedded: `title. passage_text`.

### Citation

```bibtex
@misc{gokhan2024rirag,
  title         = {RIRAG: Regulatory Information Retrieval and Answer Generation},
  author        = {Tuba Gokhan and Kexin Wang and Iryna Gurevych and Ted Briscoe},
  year          = {2024},
  eprint        = {2409.05677},
  archivePrefix = {arXiv}
}
```

## CLAPnq

**CLAPnq** (Rosenthal et al., 2024; TACL 2025) is built from Natural Questions: the questions
are real, anonymised queries that people typed into Google search, and each answerable question
is linked to the one Wikipedia passage that contains its answer.

- Corpus: 178,890 passages from 4,293 English Wikipedia pages, as cut by the authors
  (`retrieval/passages.tsv`, about 117 words per passage).
- Questions: the answerable questions of the retrieval release. The official dev split
  (300 questions) is kept as the authors published it. The official train split (1,954
  questions) is cut in two with a fixed seed (0): 500 questions to tune fusion, the other
  1,454 to report on. The authors keep their test split private.
- Licence: Apache-2.0 (`LICENSE` in the repository).

Source: <https://github.com/primeqa/clapnq>, pinned at commit
`c508d78d8c5c2eecbf172fcf5f789004206e11fb` (`CLAPNQ_COMMIT` in `src/hybrid_rag/clapnq.py`).
`hrag --dataset clapnq prepare` does a sparse checkout of `retrieval/`, `LICENSE` and
`README.md` at that commit into `data/clapnq/` (git-ignored).

### Mapping to the indexed passages

- Passage id: the dataset's `id` field (`<page id>_<start>-<end>`); every judged passage is in
  the corpus.
- Document: the Wikipedia page, with its title.
- Text indexed for full-text search and embedded: `title. passage_text`.
- There are no rule numbers, so the rule-reference channel is off for this dataset.

### Published retrieval scores

The authors report, on dev, nDCG@10 / Recall@10 of 40 / 67 for BM25, 53 / 79 for
all-MiniLM-L6-v2, 61 / 85 for BGE-base and 64 / 87 for E5-base-v2 (`README.md` of the
repository). Keyword search is clearly not the strongest channel here, which is the point of
using it next to ObliQA.

### Citation

```bibtex
@misc{rosenthal2024clapnq,
  title         = {CLAPNQ: Cohesive Long-form Answers from Passages in Natural Questions for RAG systems},
  author        = {Sara Rosenthal and Avirup Sil and Radu Florian and Salim Roukos},
  year          = {2024},
  eprint        = {2404.02103},
  archivePrefix = {arXiv}
}
```
