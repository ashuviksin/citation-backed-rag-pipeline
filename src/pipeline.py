"""Stateful citation-backed RAG pipeline (retrieve -> gate -> generate -> verify)."""

from __future__ import annotations

import re
from typing import Any, Protocol

from .prompt_templates import build_rag_prompt
from .schemas import Citation, RAGResponse, RetrievedChunk
from .vector_store import VectorStore


class AnswerGenerator(Protocol):
    """Protocol for an LLM-backed or deterministic extractive answer generator."""

    def generate(self, question: str, prompt: str, retrieved: list[RetrievedChunk]) -> tuple[str, list[Citation]]:
        ...


class ExtractiveDemoGenerator:
    """Offline generator that extracts the best-matching grounded sentence with exact citation."""

    _SPLIT = re.compile(r"(?<=[.!?])\s+")

    def generate(self, question: str, _prompt: str, retrieved: list[RetrievedChunk]) -> tuple[str, list[Citation]]:
        q_terms = {t for t in re.findall(r"[a-z0-9]+", question.lower()) if len(t) > 2}
        top = retrieved[0]
        sentences = [s.strip() for s in self._SPLIT.split(top.chunk.text) if s.strip()]

        def score_sent(sent: str) -> int:
            s_terms = set(re.findall(r"[a-z0-9]+", sent.lower()))
            return len(q_terms & s_terms)

        best_sentences = sorted(sentences, key=score_sent, reverse=True)
        selected = " ".join(best_sentences[:2]) if len(best_sentences) > 1 and score_sent(best_sentences[1]) > 0 else best_sentences[0]
        citation = Citation(
            chunk_id=top.chunk.chunk_id,
            doc_id=top.chunk.doc_id,
            section_title=top.chunk.section_title,
            lines=f"L{top.chunk.start_line}-L{top.chunk.end_line}",
            quote=selected,
        )
        return f"{selected} [{citation.chunk_id}]", [citation]


class CitationBackedRAGPipeline:
    """Mirrors a LangGraph state machine: retrieve -> relevance_gate -> generate -> verify_citations."""

    def __init__(
        self,
        vector_store: VectorStore,
        generator: AnswerGenerator | None = None,
        top_k: int = 3,
        min_relevance_score: float = 0.20,
    ) -> None:
        self.vector_store = vector_store
        self.generator = generator or ExtractiveDemoGenerator()
        self.top_k = top_k
        self.min_relevance_score = min_relevance_score

    def ask(self, question: str) -> RAGResponse:
        trace: dict[str, Any] = {"steps": ["retrieve"]}
        retrieved = self.vector_store.search(question, top_k=self.top_k)
        trace["retrieved_chunks"] = [
            {"chunk_id": rc.chunk.chunk_id, "score": rc.score} for rc in retrieved
        ]

        # Relevance gate: refuse to answer when retrieval signal is weak.
        trace["steps"].append("relevance_gate")
        if not retrieved or retrieved[0].score < self.min_relevance_score:
            top_score = retrieved[0].score if retrieved else 0.0
            trace["steps"].append("abstain")
            return RAGResponse(
                question=question,
                answer="I cannot answer this reliably from the indexed SOP documents.",
                citations=[],
                confidence="none",
                abstained=True,
                abstention_reason=(
                    f"Top retrieval score ({top_score:.4f}) is below threshold ({self.min_relevance_score:.4f})."
                ),
                trace=trace,
            )

        trace["steps"].append("generate_structured")
        prompt = build_rag_prompt(question, retrieved)
        answer, raw_citations = self.generator.generate(question, prompt, retrieved)

        # Citation verification: drop any citation that did not come from retrieved context.
        trace["steps"].append("verify_citations")
        allowed_ids = {rc.chunk.chunk_id for rc in retrieved}
        verified = [c for c in raw_citations if c.chunk_id in allowed_ids]
        dropped_count = len(raw_citations) - len(verified)
        trace["dropped_invalid_citations"] = dropped_count

        if not verified:
            trace["steps"].append("abstain")
            return RAGResponse(
                question=question,
                answer="I cannot provide a verified citation-backed answer for this question.",
                citations=[],
                confidence="none",
                abstained=True,
                abstention_reason="Generator returned zero verified citations from retrieved chunks.",
                trace=trace,
            )

        top_score = retrieved[0].score
        confidence = "high" if top_score >= 0.30 else "medium"
        trace["steps"].append("finalize")
        return RAGResponse(
            question=question,
            answer=answer,
            citations=verified,
            confidence=confidence,
            abstained=False,
            abstention_reason=None,
            trace=trace,
        )
