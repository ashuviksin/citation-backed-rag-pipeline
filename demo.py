"""Offline runnable demo + golden-set evaluation report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.chunker import load_sop_corpus
from src.evaluator import run_evaluation
from src.pipeline import CitationBackedRAGPipeline
from src.vector_store import build_vector_store


def main() -> None:
    chunks = load_sop_corpus(ROOT / "data" / "sops")
    store = build_vector_store(backend="local")
    store.index(chunks)
    pipeline = CitationBackedRAGPipeline(store, top_k=3, min_relevance_score=0.20)

    print(f"Indexed {len(chunks)} section-aware SOP chunks.\n")
    for q in [
        "What documents must be verified before activating a merchant account?",
        "When is an order logged as an SLA breach?",
        "What is the corporate employee paternity leave policy?",
    ]:
        print("=" * 72)
        print(json.dumps(pipeline.ask(q).to_dict(), indent=2))

    print("\n" + "=" * 72)
    print("GOLDEN-SET EVALUATION SUMMARY")
    summary = run_evaluation(pipeline, ROOT / "eval" / "golden_questions.json")
    print(json.dumps(summary.to_dict(), indent=2))


if __name__ == "__main__":
    main()
