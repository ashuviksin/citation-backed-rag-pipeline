"""Citation-only prompt template for grounded SOP question answering."""

from __future__ import annotations

from .schemas import RetrievedChunk

SYSTEM_PROMPT = """You are an operational SOP assistant.
Rules:
1. Answer ONLY using facts explicitly stated in the retrieved SOP chunks below.
2. Cite every claim with its exact chunk_id, doc_id, section_title, and line range.
3. If the context does not answer the question, abstain instead of guessing.
4. Return strict JSON matching the defined output schema.
"""


def build_rag_prompt(question: str, retrieved: list[RetrievedChunk]) -> str:
    context_blocks = [
        f"[{rc.chunk.chunk_id} | {rc.chunk.doc_id} | {rc.chunk.section_title} | L{rc.chunk.start_line}-L{rc.chunk.end_line} | score={rc.score}]\n{rc.chunk.text}"
        for rc in retrieved
    ]
    return "\n\n".join(
        [
            SYSTEM_PROMPT.strip(),
            "Retrieved SOP Context:\n" + "\n\n".join(context_blocks),
            f"Question: {question.strip()}",
        ]
    )
