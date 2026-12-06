"""End-to-end InsightRAG orchestration pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO, Optional

import pandas as pd

from insightrag.analyzer import DataAnalyzer
from insightrag.generator import InsightGenerator, make_embed_fn
from insightrag.ingestion import ingest_file
from insightrag.models import InsightResponse, LLMConfig, TableProfile
from insightrag.retriever import HybridRetriever


class InsightRAGPipeline:
    """Manages ingested tables/documents, hybrid retrieval, data analysis, and GenAI synthesis."""

    def __init__(self, config: Optional[LLMConfig] = None) -> None:
        self.config = config or LLMConfig()
        self.tables: dict[str, pd.DataFrame] = {}
        self.profiles: dict[str, TableProfile] = {}
        self.documents: dict[str, str] = {}
        self.retriever = HybridRetriever(embed_fn=make_embed_fn(self.config))
        self.analyzer = DataAnalyzer()
        self.generator = InsightGenerator()

    def update_config(self, config: LLMConfig) -> None:
        """Update LLM and embedding configuration without losing ingested data."""
        embedding_changed = (
            config.use_dense_embeddings != self.config.use_dense_embeddings
            or config.provider != self.config.provider
            or config.api_key != self.config.api_key
        )
        self.config = config
        if embedding_changed:
            self.retriever.set_embed_fn(make_embed_fn(config))

    def reset(self) -> None:
        """Clear all ingested datasets, documents, and retrieval indices."""
        self.tables.clear()
        self.profiles.clear()
        self.documents.clear()
        self.retriever.clear()

    def ingest_upload(self, filename: str, content: bytes | BinaryIO) -> dict:
        """Ingest an uploaded CSV, JSON, PDF, MD, or TXT file into the system."""
        parsed = ingest_file(filename, content)
        if parsed["kind"] == "table":
            self.tables[filename] = parsed["dataframe"]
            self.profiles[filename] = parsed["profile"]
        else:
            self.documents[filename] = parsed["text"]

        self.retriever.add_chunks(parsed["chunks"])
        return {
            "name": filename,
            "kind": parsed["kind"],
            "chunks_added": len(parsed["chunks"]),
        }

    def ingest_directory(self, directory: str | Path) -> list[dict]:
        """Ingest all supported files inside a directory."""
        dir_path = Path(directory)
        if not dir_path.exists():
            return []
        results = []
        for path in sorted(dir_path.iterdir()):
            if path.is_file():
                try:
                    results.append(self.ingest_upload(path.name, path.read_bytes()))
                except ValueError:
                    continue
        return results

    def ask(
        self,
        query: str,
        top_k: int = 5,
        chat_history: Optional[list[dict[str, str]]] = None,
    ) -> InsightResponse:
        """Run hybrid RAG retrieval + structured data analysis + generative synthesis."""
        retrieved = self.retriever.retrieve(query, top_k=top_k)
        plan = self.generator.plan_analysis(query, self.profiles, self.config)
        analysis = self.analyzer.analyze_query(query, self.tables, plan=plan)

        answer, provider_used, model_used = self.generator.generate_answer(
            query=query,
            retrieved=retrieved,
            analysis=analysis,
            config=self.config,
            chat_history=chat_history,
        )

        citations = []
        seen = set()
        for item in retrieved:
            cite = f"{item.chunk.source} | {item.chunk.section}"
            if cite not in seen:
                seen.add(cite)
                citations.append(cite)

        return InsightResponse(
            query=query,
            answer=answer,
            retrieved_chunks=retrieved,
            analysis=analysis,
            provider_used=provider_used,
            model_used=model_used,
            citations=citations,
        )
