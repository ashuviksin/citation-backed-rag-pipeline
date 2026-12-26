"""Unit & integration tests for chunking, citation verification, abstention, and evaluation."""

from __future__ import annotations

from pathlib import Path

from src.chunker import load_sop_corpus
from src.evaluator import run_evaluation
from src.pipeline import CitationBackedRAGPipeline
from src.schemas import Citation, RetrievedChunk
from src.vector_store import build_vector_store

ROOT = Path(__file__).resolve().parent.parent


def _build_pipeline() -> CitationBackedRAGPipeline:
    chunks = load_sop_corpus(ROOT / "data" / "sops")
    store = build_vector_store("local")
    store.index(chunks)
    return CitationBackedRAGPipeline(store, top_k=3, min_relevance_score=0.20)


def test_chunk_metadata_preserved() -> None:
    chunks = load_sop_corpus(ROOT / "data" / "sops")
    assert len(chunks) >= 10
    assert all(c.start_line > 0 and c.end_line >= c.start_line for c in chunks)
    assert any(c.doc_id == "merchant_onboarding" for c in chunks)


def test_citation_verifier_drops_hallucinated_citations() -> None:
    chunks = load_sop_corpus(ROOT / "data" / "sops")
    store = build_vector_store("local")
    store.index(chunks)

    class HallucinatingGenerator:
        def generate(self, _q: str, _p: str, _r: list[RetrievedChunk]) -> tuple[str, list[Citation]]:
            fake = Citation("ghost_doc::s99", "ghost_doc", "Fake", "L1-L2", "Made up rule.")
            return "Made up answer", [fake]

    pipeline = CitationBackedRAGPipeline(store, generator=HallucinatingGenerator())
    resp = pipeline.ask("When is an order logged as an SLA breach?")
    assert resp.abstained is True
    assert resp.citations == []
    assert resp.trace["dropped_invalid_citations"] == 1


def test_abstains_on_out_of_scope_query() -> None:
    pipeline = _build_pipeline()
    resp = pipeline.ask("How do I deploy a Kubernetes cluster on AWS EKS?")
    assert resp.abstained is True
    assert resp.confidence == "none"


def test_golden_evaluation_passes() -> None:
    pipeline = _build_pipeline()
    summary = run_evaluation(pipeline, ROOT / "eval" / "golden_questions.json")
    assert summary.retrieval_recall_at_k == 1.0
    assert summary.citation_coverage == 1.0
    assert summary.abstention_accuracy == 1.0
    assert summary.overall_pass_rate == 1.0
