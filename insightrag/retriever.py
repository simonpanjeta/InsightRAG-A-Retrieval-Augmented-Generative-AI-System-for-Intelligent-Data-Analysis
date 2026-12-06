"""Hybrid Retrieval Engine combining TF-IDF lexical similarity, token overlap, and optional dense embeddings."""

from __future__ import annotations

import re
from typing import Callable, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from insightrag.models import DocumentChunk, RetrievedChunk


def _tokenize(text: str) -> set[str]:
    """Extract lowercase alphanumeric tokens for fast lexical overlap scoring."""
    return set(re.findall(r"[a-z0-9_]+", text.lower()))


class HybridRetriever:
    """Indexes DocumentChunks and retrieves top-k relevant context using hybrid scoring."""

    def __init__(self, embed_fn: Optional[Callable[[list[str]], np.ndarray]] = None) -> None:
        self._chunks: list[DocumentChunk] = []
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._tfidf_matrix = None
        self._dense_matrix: Optional[np.ndarray] = None
        self._embed_fn = embed_fn

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @property
    def chunks(self) -> list[DocumentChunk]:
        return list(self._chunks)

    def set_embed_fn(self, embed_fn: Optional[Callable[[list[str]], np.ndarray]]) -> None:
        """Update optional dense embedding function and recompute dense vectors if chunks exist."""
        self._embed_fn = embed_fn
        self._dense_matrix = None
        if self._embed_fn is not None and self._chunks:
            self._build_dense_index()

    def clear(self) -> None:
        """Reset all indexed chunks and matrices."""
        self._chunks = []
        self._vectorizer = None
        self._tfidf_matrix = None
        self._dense_matrix = None

    def add_chunks(self, chunks: list[DocumentChunk]) -> None:
        """Add chunks (replacing existing chunks from the same source if re-uploaded) and rebuild index."""
        if not chunks:
            return
        incoming_sources = {c.source for c in chunks}
        self._chunks = [c for c in self._chunks if c.source not in incoming_sources]
        self._chunks.extend(chunks)
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        if not self._chunks:
            self._vectorizer = None
            self._tfidf_matrix = None
            self._dense_matrix = None
            return

        corpus = [
            f"{c.source} | {c.section}\n{c.content}"
            for c in self._chunks
        ]
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        self._tfidf_matrix = self._vectorizer.fit_transform(corpus)
        self._dense_matrix = None
        if self._embed_fn is not None:
            self._build_dense_index()

    def _build_dense_index(self) -> None:
        if self._embed_fn is None or not self._chunks:
            return
        try:
            texts = [f"{c.section}: {c.content}" for c in self._chunks]
            vectors = self._embed_fn(texts)
            if vectors is not None and len(vectors) == len(self._chunks):
                norms = np.linalg.norm(vectors, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                self._dense_matrix = vectors / norms
        except Exception:
            # Gracefully fall back to lexical retrieval if embedding API fails
            self._dense_matrix = None

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        doc_types: Optional[set[str]] = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top-k chunks ranked by hybrid TF-IDF + keyword overlap + optional dense similarity."""
        if not self._chunks or not query.strip():
            return []

        query_vec = self._vectorizer.transform([query])
        tfidf_scores = cosine_similarity(query_vec, self._tfidf_matrix).flatten()

        query_tokens = _tokenize(query)
        overlap_scores = np.zeros(len(self._chunks), dtype=float)
        if query_tokens:
            for i, chunk in enumerate(self._chunks):
                chunk_tokens = _tokenize(f"{chunk.source} {chunk.section} {chunk.content}")
                overlap_scores[i] = len(query_tokens & chunk_tokens) / max(1, len(query_tokens))

        lexical_scores = 0.7 * tfidf_scores + 0.3 * overlap_scores

        dense_scores = np.zeros(len(self._chunks), dtype=float)
        has_dense = False
        if self._embed_fn is not None and self._dense_matrix is not None:
            try:
                q_emb = self._embed_fn([query])[0]
                q_norm = np.linalg.norm(q_emb)
                if q_norm > 0:
                    q_emb = q_emb / q_norm
                    dense_scores = np.clip(self._dense_matrix @ q_emb, 0.0, 1.0)
                    has_dense = True
            except Exception:
                has_dense = False

        combined = (0.45 * lexical_scores + 0.55 * dense_scores) if has_dense else lexical_scores

        ranked_indices = np.argsort(combined)[::-1]
        results: list[RetrievedChunk] = []
        for idx in ranked_indices:
            chunk = self._chunks[int(idx)]
            if doc_types and chunk.doc_type not in doc_types:
                continue
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=round(float(combined[idx]), 4),
                    lexical_score=round(float(lexical_scores[idx]), 4),
                    dense_score=round(float(dense_scores[idx]), 4),
                )
            )
            if len(results) >= top_k:
                break

        return results
