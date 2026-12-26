"""Vector store abstraction: local zero-dependency TF-IDF fallback + optional ChromaDB."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Protocol

from .schemas import Chunk, RetrievedChunk

_STOPWORDS = frozenset(
    {
        "the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "and", "or",
        "in", "on", "for", "with", "at", "by", "from", "as", "if", "it", "that", "this",
        "what", "when", "how", "do", "does", "can", "must", "should", "after", "before",
    }
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1]


class VectorStore(Protocol):
    def index(self, chunks: list[Chunk]) -> None: ...
    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]: ...


class LocalTFIDFVectorStore:
    """Deterministic cosine TF-IDF retriever requiring zero external dependencies."""

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._idf: dict[str, float] = {}
        self._vectors: list[dict[str, float]] = []

    def index(self, chunks: list[Chunk]) -> None:
        self._chunks = list(chunks)
        doc_freq: Counter[str] = Counter()
        tokenized_docs: list[list[str]] = []

        for chunk in self._chunks:
            tokens = _tokenize(f"{chunk.doc_title} {chunk.section_title} {chunk.text}")
            tokenized_docs.append(tokens)
            for term in set(tokens):
                doc_freq[term] += 1

        total = max(len(self._chunks), 1)
        self._idf = {term: math.log((total + 1) / (df + 1)) + 1.0 for term, df in doc_freq.items()}
        self._vectors = [self._to_vector(tokens) for tokens in tokenized_docs]

    def _to_vector(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        vec = {t: c * self._idf.get(t, 0.0) for t, c in counts.items() if t in self._idf}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        q_vec = self._to_vector(_tokenize(query))
        if not q_vec:
            return []
        scored: list[RetrievedChunk] = []
        for chunk, d_vec in zip(self._chunks, self._vectors):
            score = sum(q_val * d_vec.get(term, 0.0) for term, q_val in q_vec.items())
            if score > 0:
                scored.append(RetrievedChunk(chunk=chunk, score=round(score, 4)))
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]


class ChromaVectorStore:
    """Optional ChromaDB adapter used when `chromadb` is installed."""

    def __init__(self, collection_name: str = "ops_sops", persist_dir: str | None = None) -> None:
        try:
            import chromadb  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("Install chromadb (`pip install chromadb`) to use ChromaVectorStore.") from exc

        self._client = (
            chromadb.PersistentClient(path=persist_dir) if persist_dir else chromadb.EphemeralClient()
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )
        self._chunk_map: dict[str, Chunk] = {}

    def index(self, chunks: list[Chunk]) -> None:
        self._chunk_map = {c.chunk_id: c for c in chunks}
        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[f"{c.doc_title} - {c.section_title}\n{c.text}" for c in chunks],
            metadatas=[
                {
                    "doc_id": c.doc_id,
                    "section_title": c.section_title,
                    "start_line": c.start_line,
                    "end_line": c.end_line,
                }
                for c in chunks
            ],
        )

    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        res = self._collection.query(query_texts=[query], n_results=top_k)
        ids = res["ids"][0]
        distances = res["distances"][0]
        out: list[RetrievedChunk] = []
        for cid, dist in zip(ids, distances):
            if cid in self._chunk_map:
                out.append(RetrievedChunk(chunk=self._chunk_map[cid], score=round(max(0.0, 1.0 - dist), 4)))
        return out


def build_vector_store(backend: str = "local", persist_dir: str | None = None) -> VectorStore:
    if backend == "chroma":
        return ChromaVectorStore(persist_dir=persist_dir)
    if backend == "local":
        return LocalTFIDFVectorStore()
    raise ValueError(f"Unsupported vector store backend: {backend}")
