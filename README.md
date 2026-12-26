# Citation-Backed RAG Pipeline for Operational SOPs (Portfolio Demo)

> **Sanitized Reference Implementation:** Uses 100% synthetic food-delivery Standard Operating Procedures (no proprietary company docs, keys, or customer data). Demonstrates grounded retrieval, structured JSON outputs, citation verification, safe abstention, and an evaluation harness.

## Architecture

```mermaid
flowchart LR
    U[Operator Question] --> R[Retrieve Top-K Chunks<br/>ChromaDB or Local TF-IDF]
    R --> G{Relevance Gate<br/>min_score threshold}
    G -- Low Score --> A[Safe Abstention<br/>Structured JSON]
    G -- Pass --> Gen[Structured Generator<br/>Prompt + JSON Schema]
    Gen --> V[Citation Verifier<br/>Strip/Flag Unsupported Claims]
    V --> O[Auditable JSON Output<br/>answer + citations + confidence]
```

## Key Design Choices

- **Section-Aware Chunking (`src/chunker.py`):** Splits Markdown SOPs by heading while preserving `doc_id`, `section_title`, and line numbers so every retrieved passage has a human-auditable citation.
- **Pluggable Vector Store (`src/vector_store.py`):** Uses **ChromaDB** when installed and enabled (`backend="chroma"`), and includes a deterministic zero-dependency cosine TF-IDF fallback (`backend="local"`) so CI tests and offline demos run instantly without model downloads or API keys.
- **Relevance Gate & Safe Abstention (`src/pipeline.py`):** When retrieved context falls below `min_relevance_score`, the pipeline refuses to guess and returns `abstained: true` with an explicit reason.
- **Structured JSON Outputs (`src/schemas.py`):** Enforces a strict contract (`answer`, `citations[]`, `confidence`, `abstained`, `abstention_reason`, `trace`).
- **Citation Verification & Evaluation Harness (`src/evaluator.py`):** Validates that every cited `chunk_id` actually came from the retrieved set and scores a synthetic golden test set (`eval/golden_questions.json`) on:
  - **Hit Rate / Retrieval Recall**
  - **Citation Coverage & Validity**
  - **Abstention Accuracy** (correctly refusing out-of-scope questions)

## Quickstart (Zero API Keys Required)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Run end-to-end demo + evaluation harness
python demo.py

# 2. Run unit & integration tests
pytest -v
```

### Enabling ChromaDB + LangChain / LangGraph

Install the optional extras noted in `requirements.txt` and switch `vector_store = build_vector_store(backend="chroma")` plus plug your LLM client into the `AnswerGenerator` protocol in `src/pipeline.py`.

## Project Structure

```text
02_citation_backed_rag_pipeline/
├── data/sops/                     # 4 synthetic food-delivery SOP markdown docs
├── eval/golden_questions.json     # 8 synthetic eval cases (incl. out-of-scope refusals)
├── src/
│   ├── schemas.py                 # Structured JSON output & citation dataclasses
│   ├── chunker.py                 # Section-aware Markdown chunker with metadata
│   ├── vector_store.py            # Local TF-IDF fallback + optional ChromaDB adapter
│   ├── prompt_templates.py        # Grounded citation-only prompt template
│   ├── pipeline.py                # Stateful retrieve -> gate -> generate -> verify pipeline
│   └── evaluator.py               # Golden-set evaluation criteria runner
├── tests/test_pipeline.py         # Retrieval, citation verification, abstention & eval tests
├── demo.py                        # Offline runnable demo + eval report
└── rag_architecture_carousel.html # 7-slide LinkedIn PDF carousel source
```

## Author

**Ashutosh Vikram Singh** — Generative AI Engineer  
[LinkedIn](https://www.linkedin.com/in/ashuviksin/) · ashuviksin@gmail.com
