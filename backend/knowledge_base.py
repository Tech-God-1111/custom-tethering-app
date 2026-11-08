"""Local photography reference notes for the AI coordinator.

Only plain ``.txt`` and ``.md`` files inside ``backend/knowledge`` are read.
An empty or missing directory is valid and never raises.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

try:  # support both launch modes
    from .config import KNOWLEDGE_DIR
except ImportError:  # pragma: no cover
    from config import KNOWLEDGE_DIR

MAX_FILE_BYTES = 256 * 1024
MAX_DOCUMENTS = 50
MAX_CONTEXT_CHARS = 3500

STOPWORDS = {
    "the", "and", "for", "with", "how", "what", "why", "when", "where", "this",
    "that", "from", "into", "about", "should", "would", "could", "have", "has",
    "you", "your", "are", "was", "were", "can", "use", "using", "best", "good",
    "photo", "photos", "photograph", "photography", "camera", "settings", "shot",
    "shoot", "shooting", "take", "taking", "get", "make", "need", "want", "not",
    "but", "its", "it's", "on", "in", "at", "to", "of", "a", "an", "is", "be",
    "do", "does", "my", "me", "i", "we", "they", "as", "or", "if", "than",
}


class KnowledgeBase:
    def __init__(self, directory: str | Path | None = None) -> None:
        self.directory = Path(directory) if directory else Path(KNOWLEDGE_DIR)
        self._documents: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.directory.is_dir():
            return

        paths = sorted(
            path
            for path in self.directory.rglob("*")
            if path.is_file() and path.suffix.lower() in {".txt", ".md"}
        )[:MAX_DOCUMENTS]

        for path in paths:
            try:
                if path.stat().st_size > MAX_FILE_BYTES:
                    continue
                text = path.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                continue
            if not text:
                continue
            self._documents.append(
                {
                    "name": path.name,
                    "relative": str(path.relative_to(self.directory)),
                    "text": text,
                }
            )

    def build_context(self, question: str, max_chars: int = MAX_CONTEXT_CHARS) -> str:
        if not self._documents:
            return (
                "No local photography reference notes are available. Use general "
                "photographic principles and clearly mark any D5200-specific claim "
                "as general guidance rather than a verified camera fact."
            )

        terms = self._terms(question)
        paragraphs: list[tuple[int, str, str]] = []

        for document in self._documents:
            title_terms = self._terms(document["name"])
            title_bonus = len(terms & title_terms) * 2
            for paragraph in self._paragraphs(document["text"]):
                lowered = paragraph.lower()
                score = title_bonus + sum(lowered.count(term) for term in terms)
                paragraphs.append((score, document["relative"], paragraph))

        ranked = sorted(paragraphs, key=lambda item: item[0], reverse=True)
        selected = [item for item in ranked if item[0] > 0][:5]
        if not selected:
            # No keyword match: provide a short, bounded overview rather than
            # letting the model pretend it consulted relevant notes.
            selected = ranked[:2]

        sections = []
        used = 0
        for score, source, paragraph in selected:
            block = f"[Source: {source}]\n{paragraph.strip()}"
            if used + len(block) > max_chars:
                remaining = max_chars - used
                if remaining < 160:
                    break
                block = block[:remaining].rstrip()
            sections.append(block)
            used += len(block) + 2

        if not sections:
            return "No relevant local reference notes were found for this question."
        return "\n\n".join(sections)

    def status(self) -> dict[str, Any]:
        return {
            "available": bool(self._documents),
            "documents": len(self._documents),
            "names": [document["name"] for document in self._documents],
            "directory": str(self.directory),
        }

    @staticmethod
    def _terms(text: str) -> set[str]:
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        return {
            token
            for token in tokens
            if len(token) >= 3 and token not in STOPWORDS
        }

    @staticmethod
    def _paragraphs(text: str) -> list[str]:
        chunks = [chunk.strip() for chunk in re.split(r"\n\s*\n", text)]
        result = [chunk for chunk in chunks if len(chunk) >= 20]
        if result:
            return result

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return ["\n".join(lines)] if lines else []
