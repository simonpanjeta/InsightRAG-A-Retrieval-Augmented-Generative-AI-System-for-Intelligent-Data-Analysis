"""Core data models for InsightRAG."""

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class DocumentChunk:
    """A single indexed text chunk from a document or generated data card."""

    chunk_id: str
    source: str
    doc_type: str  # "document" | "data_profile" | "data_summary"
    content: str
    section: str = "General"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievedChunk:
    """A retrieved chunk paired with its relevance score."""

    chunk: DocumentChunk
    score: float
    lexical_score: float = 0.0
    dense_score: float = 0.0


@dataclass
class TableProfile:
    """Schema and statistical profile of an ingested structured table."""

    name: str
    row_count: int
    column_count: int
    columns: list[str]
    numeric_columns: list[str]
    categorical_columns: list[str]
    missing_counts: dict[str, int]
    numeric_summary: dict[str, dict[str, float]]
    anomalies: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class AnalysisResult:
    """Output of structured data analysis for a user query or dataset overview."""

    table_name: str
    summary_text: str
    metrics_computed: dict[str, Any] = field(default_factory=dict)
    result_records: list[dict[str, Any]] = field(default_factory=list)
    figure: Optional[Any] = None  # plotly.graph_objects.Figure
    chart_title: str = ""
    anomalies: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class LLMConfig:
    """Configuration for the generative synthesis and optional embedding backend."""

    provider: str = "local"  # "local" | "gemini" | "openai" | "ollama"
    model: str = "local-analytical"
    api_key: str = ""
    base_url: str = ""
    temperature: float = 0.2
    use_dense_embeddings: bool = False


@dataclass
class InsightResponse:
    """Complete RAG + Data Analysis response returned to the user."""

    query: str
    answer: str
    retrieved_chunks: list[RetrievedChunk]
    analysis: Optional[AnalysisResult] = None
    provider_used: str = "local"
    model_used: str = "local-analytical"
    citations: list[str] = field(default_factory=list)
