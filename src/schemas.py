"""Structured JSON output schemas for auditable citation-backed RAG."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    section_title: str
    start_line: int
    end_line: int
    text: str


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float


@dataclass(frozen=True)
class Citation:
    chunk_id: str
    doc_id: str
    section_title: str
    lines: str
    quote: str


@dataclass(frozen=True)
class RAGResponse:
    question: str
    answer: str
    citations: list[Citation]
    confidence: str  # "high" | "medium" | "none"
    abstained: bool
    abstention_reason: str | None
    trace: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


STRUCTURED_OUTPUT_JSON_SCHEMA = {
    "type": "object",
    "required": ["question", "answer", "citations", "confidence", "abstained"],
    "properties": {
        "question": {"type": "string"},
        "answer": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["chunk_id", "doc_id", "section_title", "lines", "quote"],
            },
        },
        "confidence": {"type": "string", "enum": ["high", "medium", "none"]},
        "abstained": {"type": "boolean"},
        "abstention_reason": {"type": ["string", "null"]},
    },
}
