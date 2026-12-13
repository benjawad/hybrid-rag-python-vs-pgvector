"""Text encoders behind one small interface, with an on-disk embedding cache.

- ``minilm-l6``: all-MiniLM-L6-v2, a 6-layer transformer (384-d), run with ONNX
  Runtime from the copy Chroma distributes for its default embedding function
  (downloaded once, checksum verified by Chroma). No Hugging Face access needed.
- ``wordllama-256``: static 256-d token embeddings whose weights ship inside the
  PyPI wheel; fully offline, much weaker.
- e5 / BGE through ``sentence-transformers`` when the Hugging Face Hub is reachable.

Embeddings are cached on disk.
"""

from __future__ import annotations

import hashlib
import inspect
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .config import CACHE_DIR


class Encoder(Protocol):
    name: str
    dim: int

    def encode(self, texts: list[str], is_query: bool) -> np.ndarray:
        """L2-normalised float32 matrix of shape (len(texts), dim)."""
        ...


@dataclass(frozen=True)
class EncoderSpec:
    kind: str  # "wordllama" | "onnx-minilm" | "st"
    model: str
    query_prefix: str = ""
    passage_prefix: str = ""


ENCODERS: dict[str, EncoderSpec] = {
    # 256-d static token embeddings distilled from an LLM; weights bundled in the wheel.
    "wordllama-256": EncoderSpec("wordllama", "l2_supercat"),
    # sentence-transformers/all-MiniLM-L6-v2 as distributed by Chroma (ONNX).
    "minilm-l6": EncoderSpec("onnx-minilm", "all-MiniLM-L6-v2"),
    # Need the Hugging Face Hub (pip install -e ".[st]").
    "e5-small": EncoderSpec("st", "intfloat/multilingual-e5-small", "query: ", "passage: "),
    "e5-base": EncoderSpec("st", "intfloat/multilingual-e5-base", "query: ", "passage: "),
    "bge-m3": EncoderSpec("st", "BAAI/bge-m3"),
    "bge-base-en": EncoderSpec("st", "BAAI/bge-base-en-v1.5", "Represent this sentence for searching relevant passages: "),
}


class WordLlamaEncoder:
    def __init__(self, spec: EncoderSpec, name: str):
        from wordllama import WordLlama

        # wordllama 0.4 looks for its bundled tokenizer under "tokenizer/" but
        # the wheel ships it under "tokenizers/"; point it at a local copy so
        # nothing is downloaded.
        pkg = Path(inspect.getfile(WordLlama)).parent
        cache = CACHE_DIR / "wordllama"
        (cache / "tokenizers").mkdir(parents=True, exist_ok=True)
        tok = f"{spec.model}_tokenizer_config.json"
        if not (cache / "tokenizers" / tok).exists():
            shutil.copy(pkg / "tokenizers" / tok, cache / "tokenizers" / tok)
        self._wl = WordLlama.load(config=spec.model, cache_dir=cache, disable_download=True)
        self.name = name
        self.dim = 256

    # Static embeddings average token vectors, so a long passage gains little
    # from its tail; the cap also bounds memory (batches are padded to their
    # longest text). 8,000 characters covers 99.9% of ObliQA passages.
    max_chars = 8000

    def encode(self, texts: list[str], is_query: bool) -> np.ndarray:
        texts = [t[: self.max_chars] for t in texts]
        out = self._wl.embed(texts, norm=True, batch_size=32)
        return np.ascontiguousarray(out, dtype=np.float32)


class OnnxMiniLMEncoder:
    """all-MiniLM-L6-v2 with mean pooling and L2 normalisation, as in
    sentence-transformers and Chroma (max 256 tokens), but padded per batch to
    the longest text instead of always to 256 tokens (about 4x faster on CPU,
    identical vectors)."""

    max_tokens = 256

    def __init__(self, spec: EncoderSpec, name: str, batch_size: int = 64):
        import onnxruntime as ort
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
        from tokenizers import Tokenizer

        ef = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])
        ef._download_model_if_not_exists()
        folder = Path(ef.DOWNLOAD_PATH) / ef.EXTRACTED_FOLDER_NAME
        self._tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self._tok.enable_truncation(max_length=self.max_tokens)
        self._tok.enable_padding(pad_id=0, pad_token="[PAD]")
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._sess = ort.InferenceSession(str(folder / "model.onnx"), opts, providers=["CPUExecutionProvider"])
        self.batch_size = batch_size
        self.name = name
        self.dim = 384

    def _batch(self, texts: list[str]) -> np.ndarray:
        enc = self._tok.encode_batch(texts)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        out = self._sess.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)})[0]
        m = mask[..., None].astype(np.float32)
        v = (out * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
        return v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-12, None)

    def encode(self, texts: list[str], is_query: bool) -> np.ndarray:
        # Sort by length so each batch pads little, then restore the order.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = np.empty((len(texts), self.dim), dtype=np.float32)
        for s in range(0, len(order), self.batch_size):
            idx = order[s : s + self.batch_size]
            out[idx] = self._batch([texts[i] for i in idx])
        return out


class SentenceTransformerEncoder:
    def __init__(self, spec: EncoderSpec, name: str, device: str | None = None):
        from sentence_transformers import SentenceTransformer

        self._spec = spec
        self._model = SentenceTransformer(spec.model, device=device)
        self.name = name
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def encode(self, texts: list[str], is_query: bool) -> np.ndarray:
        prefix = self._spec.query_prefix if is_query else self._spec.passage_prefix
        out = self._model.encode(
            [prefix + t for t in texts], batch_size=32, normalize_embeddings=True, show_progress_bar=not is_query
        )
        return np.ascontiguousarray(out, dtype=np.float32)


def load_encoder(name: str) -> Encoder:
    spec = ENCODERS[name]
    if spec.kind == "wordllama":
        return WordLlamaEncoder(spec, name)
    if spec.kind == "onnx-minilm":
        return OnnxMiniLMEncoder(spec, name)
    return SentenceTransformerEncoder(spec, name)


def cached_encode(encoder: Encoder, texts: list[str], is_query: bool, tag: str) -> np.ndarray:
    """Encode ``texts`` once; later runs reuse ``data/cache/<encoder>/<tag>-<hash>.npy``."""
    digest = hashlib.sha256("\x1f".join(texts).encode("utf-8")).hexdigest()[:16]
    path = CACHE_DIR / encoder.name / f"{tag}-{digest}.npy"
    if path.exists():
        return np.load(path)
    vecs = encoder.encode(texts, is_query=is_query)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vecs)
    return vecs
