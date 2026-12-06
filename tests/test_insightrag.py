"""Unit and end-to-end integration tests for InsightRAG."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from insightrag import InsightRAGPipeline, LLMConfig
from insightrag.ingestion import chunk_text, ingest_file

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample"


def test_chunk_text_respects_headings_and_overlap():
    text = "# Section One\n\nFirst paragraph with facts.\n\n# Section Two\n\nSecond paragraph details."
    chunks = chunk_text(text, source="notes.md", chunk_size=200, overlap=20)
    assert len(chunks) == 2
    assert chunks[0].section == "Section One"
    assert chunks[1].section == "Section Two"
    assert chunks[0].chunk_id == "notes.md::chunk_0"


def test_ingest_json_table_and_profile():
    payload = json.dumps(
        [
            {"region": "North", "revenue": 100, "cost": 40},
            {"region": "South", "revenue": 200, "cost": 60},
            {"region": "East", "revenue": 150, "cost": 50},
            {"region": "West", "revenue": 120, "cost": 45},
            {"region": "Central", "revenue": 900, "cost": 100},
        ]
    ).encode("utf-8")

    parsed = ingest_file("sales.json", payload)
    assert parsed["kind"] == "table"
    assert parsed["profile"].row_count == 5
    assert "revenue" in parsed["profile"].numeric_columns
    assert len(parsed["chunks"]) >= 2


def test_pipeline_sample_ingestion_and_cross_modal_rag():
    pipeline = InsightRAGPipeline()
    results = pipeline.ingest_directory(SAMPLE_DIR)
    assert len(results) == 3
    assert "sales_performance_2025.csv" in pipeline.tables
    assert "customer_feedback_summary.md" in pipeline.documents
    assert pipeline.retriever.chunk_count >= 5

    response = pipeline.ask(
        "Why did Europe Enterprise churn spike in 2025 and what is the critical KPI threshold?"
    )
    assert response.provider_used == "local"
    assert response.analysis is not None
    assert response.analysis.figure is not None
    assert len(response.retrieved_chunks) > 0
    assert "Europe" in response.analysis.summary_text
    assert any("customer_feedback_summary.md" in c for c in response.citations)
    assert "GDPR" in response.answer or "Frankfurt" in response.answer


def test_pipeline_trend_and_correlation_queries():
    pipeline = InsightRAGPipeline()
    pipeline.ingest_directory(SAMPLE_DIR)

    trend_resp = pipeline.ask("Show the revenue trend over quarter by region.")
    assert trend_resp.analysis is not None
    assert trend_resp.analysis.figure is not None
    assert "2025-Q1" in trend_resp.analysis.summary_text
    assert "2025-Q4" in trend_resp.analysis.summary_text

    corr_resp = pipeline.ask("What is the correlation between revenue and churn?")
    assert corr_resp.analysis is not None
    assert "top_correlations" in corr_resp.analysis.metrics_computed
    assert corr_resp.analysis.figure is not None


def test_hybrid_retriever_with_custom_dense_embeddings():
    def mock_embed(texts: list[str]) -> np.ndarray:
        vectors = []
        for t in texts:
            low = t.lower()
            vectors.append(
                [
                    1.0 if "gdpr" in low or "frankfurt" in low else 0.1,
                    1.0 if "apac" in low or "singapore" in low else 0.1,
                    1.0 if "churn" in low else 0.1,
                ]
            )
        return np.asarray(vectors, dtype=float)

    pipeline = InsightRAGPipeline()
    pipeline.ingest_directory(SAMPLE_DIR)
    pipeline.retriever.set_embed_fn(mock_embed)

    hits = pipeline.retriever.retrieve("Frankfurt GDPR delay", top_k=3)
    assert len(hits) == 3
    assert hits[0].dense_score > 0
    assert hits[0].chunk.source == "customer_feedback_summary.md"


def test_unsupported_file_raises_value_error():
    with pytest.raises(ValueError, match="Unsupported file type"):
        ingest_file("binary.exe", b"1234")


def test_streamlit_app_renders_and_handles_sample_prompt():
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=25).run()
    assert not at.exception
    assert len(at.tabs) == 3
    assert len(at.metric) >= 7

