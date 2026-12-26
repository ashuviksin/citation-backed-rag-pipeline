"""Section-aware Markdown chunker preserving doc/section/line metadata for citations."""

from __future__ import annotations

from pathlib import Path

from .schemas import Chunk


def chunk_markdown_file(path: Path) -> list[Chunk]:
    """Split a Markdown SOP file by H2 headings while tracking exact line ranges."""
    raw_lines = path.read_text(encoding="utf-8").splitlines()
    doc_id = path.stem
    doc_title = doc_id.replace("_", " ").title()

    sections: list[tuple[str, int, int, list[str]]] = []
    current_title = "Overview"
    current_start = 1
    current_body: list[str] = []

    for idx, line in enumerate(raw_lines, start=1):
        if line.startswith("# ") and not sections and not current_body:
            doc_title = line[2:].strip()
            continue
        if line.startswith("## "):
            if current_body and any(l.strip() for l in current_body):
                sections.append((current_title, current_start, idx - 1, current_body))
            current_title = line[3:].strip()
            current_start = idx
            current_body = []
        else:
            current_body.append(line)

    if current_body and any(l.strip() for l in current_body):
        sections.append((current_title, current_start, len(raw_lines), current_body))

    chunks: list[Chunk] = []
    for sec_idx, (title, start, end, body_lines) in enumerate(sections, start=1):
        body_text = "\n".join(l.strip() for l in body_lines if l.strip())
        if not body_text:
            continue
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}::s{sec_idx}",
                doc_id=doc_id,
                doc_title=doc_title,
                section_title=title,
                start_line=start,
                end_line=end,
                text=body_text,
            )
        )
    return chunks


def load_sop_corpus(directory: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for md_file in sorted(directory.glob("*.md")):
        chunks.extend(chunk_markdown_file(md_file))
    return chunks
