"""Lightweight golden-set evaluation harness for citation-backed RAG pipelines."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .pipeline import CitationBackedRAGPipeline


@dataclass(frozen=True)
class EvalCaseResult:
    id: str
    question: str
    expected_doc: str | None
    should_abstain: bool
    abstained: bool
    retrieved_expected_doc: bool
    has_valid_citation: bool
    passed: bool


@dataclass(frozen=True)
class EvalSummary:
    total_cases: int
    answerable_cases: int
    unanswerable_cases: int
    retrieval_recall_at_k: float
    citation_coverage: float
    abstention_accuracy: float
    overall_pass_rate: float
    results: list[EvalCaseResult]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_evaluation(pipeline: CitationBackedRAGPipeline, golden_path: Path) -> EvalSummary:
    cases = json.loads(golden_path.read_text(encoding="utf-8"))
    results: list[EvalCaseResult] = []

    answerable = 0
    unanswerable = 0
    recall_hits = 0
    citation_hits = 0
    abstention_hits = 0

    for case in cases:
        resp = pipeline.ask(case["question"])
        should_abstain = bool(case.get("should_abstain", False))
        expected_doc = case.get("expected_doc")

        if should_abstain:
            unanswerable += 1
            passed = resp.abstained
            if passed:
                abstention_hits += 1
            results.append(
                EvalCaseResult(
                    id=case["id"],
                    question=case["question"],
                    expected_doc=None,
                    should_abstain=True,
                    abstained=resp.abstained,
                    retrieved_expected_doc=False,
                    has_valid_citation=bool(resp.citations),
                    passed=passed,
                )
            )
        else:
            answerable += 1
            retrieved_docs = {c["chunk_id"].split("::")[0] for c in resp.trace.get("retrieved_chunks", [])}
            recalled = expected_doc in retrieved_docs
            cited = (not resp.abstained) and any(c.doc_id == expected_doc for c in resp.citations)
            if recalled:
                recall_hits += 1
            if cited:
                citation_hits += 1
            passed = recalled and cited
            results.append(
                EvalCaseResult(
                    id=case["id"],
                    question=case["question"],
                    expected_doc=expected_doc,
                    should_abstain=False,
                    abstained=resp.abstained,
                    retrieved_expected_doc=recalled,
                    has_valid_citation=cited,
                    passed=passed,
                )
            )

    total = max(len(results), 1)
    overall_passes = sum(1 for r in results if r.passed)
    return EvalSummary(
        total_cases=len(results),
        answerable_cases=answerable,
        unanswerable_cases=unanswerable,
        retrieval_recall_at_k=round(recall_hits / max(answerable, 1), 3),
        citation_coverage=round(citation_hits / max(answerable, 1), 3),
        abstention_accuracy=round(abstention_hits / max(unanswerable, 1), 3),
        overall_pass_rate=round(overall_passes / total, 3),
        results=results,
    )
