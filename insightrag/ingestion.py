"""Multi-modal ingestion for structured tables (CSV/JSON) and unstructured docs (PDF/MD/TXT)."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd
from pypdf import PdfReader

from insightrag.models import DocumentChunk, TableProfile

SUPPORTED_TABLE_EXTS = {".csv", ".json"}
SUPPORTED_DOC_EXTS = {".pdf", ".md", ".txt"}


def _clean_text(text: str) -> str:
    """Normalize whitespace while preserving paragraph breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(
    text: str,
    source: str,
    doc_type: str = "document",
    chunk_size: int = 750,
    overlap: int = 120,
) -> list[DocumentChunk]:
    """Split text into overlapping chunks while respecting markdown headings/paragraphs."""
    cleaned = _clean_text(text)
    if not cleaned:
        return []

    sections = _split_by_headings(cleaned)
    chunks: list[DocumentChunk] = []
    idx = 0

    for section_title, section_body in sections:
        paragraphs = [p.strip() for p in section_body.split("\n\n") if p.strip()]
        buffer = ""
        for para in paragraphs:
            candidate = f"{buffer}\n\n{para}".strip() if buffer else para
            if len(candidate) <= chunk_size:
                buffer = candidate
            else:
                if buffer:
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{source}::chunk_{idx}",
                            source=source,
                            doc_type=doc_type,
                            section=section_title,
                            content=buffer,
                            metadata={"chunk_index": idx},
                        )
                    )
                    idx += 1
                    tail = buffer[-overlap:] if overlap > 0 and len(buffer) > overlap else ""
                    buffer = f"{tail}\n{para}".strip() if tail else para
                else:
                    # Single long paragraph fallback split
                    for start in range(0, len(para), max(1, chunk_size - overlap)):
                        piece = para[start : start + chunk_size].strip()
                        if piece:
                            chunks.append(
                                DocumentChunk(
                                    chunk_id=f"{source}::chunk_{idx}",
                                    source=source,
                                    doc_type=doc_type,
                                    section=section_title,
                                    content=piece,
                                    metadata={"chunk_index": idx},
                                )
                            )
                            idx += 1
                    buffer = ""

        if buffer:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{source}::chunk_{idx}",
                    source=source,
                    doc_type=doc_type,
                    section=section_title,
                    content=buffer,
                    metadata={"chunk_index": idx},
                )
            )
            idx += 1

    return chunks


def _split_by_headings(text: str) -> list[tuple[str, str]]:
    """Group text blocks under markdown headings when present."""
    lines = text.split("\n")
    sections: list[tuple[str, str]] = []
    current_title = "General"
    current_lines: list[str] = []

    for line in lines:
        heading_match = re.match(r"^#{1,3}\s+(.+)$", line.strip())
        if heading_match:
            if current_lines:
                body = "\n".join(current_lines).strip()
                if body:
                    sections.append((current_title, body))
                current_lines = []
            current_title = heading_match.group(1).strip()
        else:
            current_lines.append(line)

    if current_lines:
        body = "\n".join(current_lines).strip()
        if body:
            sections.append((current_title, body))

    return sections or [("General", text)]


def read_document_bytes(filename: str, raw_bytes: bytes) -> str:
    """Extract text from PDF, Markdown, or plain text bytes."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = []
        for page_num, page in enumerate(reader.pages, start=1):
            extracted = page.extract_text() or ""
            if extracted.strip():
                pages.append(f"## Page {page_num}\n{extracted.strip()}")
        return "\n\n".join(pages)
    if ext in {".md", ".txt"}:
        return raw_bytes.decode("utf-8", errors="replace")
    raise ValueError(f"Unsupported document extension: {ext}")


def read_table_bytes(filename: str, raw_bytes: bytes) -> pd.DataFrame:
    """Load a CSV or JSON file into a normalized pandas DataFrame."""
    ext = Path(filename).suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(io.BytesIO(raw_bytes))
    elif ext == ".json":
        payload = json.loads(raw_bytes.decode("utf-8", errors="replace"))
        if isinstance(payload, list):
            df = pd.DataFrame(payload)
        elif isinstance(payload, dict):
            # Support {"data": [...]} or column-oriented dicts
            for key in ("data", "records", "rows", "items"):
                if key in payload and isinstance(payload[key], list):
                    df = pd.DataFrame(payload[key])
                    break
            else:
                df = pd.DataFrame(payload)
        else:
            raise ValueError("JSON must be a list of records or object of arrays.")
    else:
        raise ValueError(f"Unsupported table extension: {ext}")

    df.columns = [str(col).strip() for col in df.columns]
    return df


def detect_numeric_anomalies(df: pd.DataFrame, z_threshold: float = 2.0) -> list[dict]:
    """Identify statistical outliers across numeric columns using z-score."""
    anomalies: list[dict] = []
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    label_cols = [c for c in df.columns if c not in numeric_cols][:4]

    for col in numeric_cols:
        series = df[col].dropna()
        if len(series) < 5:
            continue
        std = float(series.std(ddof=0))
        if std == 0:
            continue
        mean = float(series.mean())
        z_scores = (series - mean) / std
        outlier_idx = z_scores[z_scores.abs() >= z_threshold].index.tolist()
        for idx in outlier_idx[:5]:
            row = df.loc[idx]
            context = ", ".join(f"{c}={row[c]}" for c in label_cols)
            anomalies.append(
                {
                    "column": col,
                    "value": round(float(row[col]), 4),
                    "mean": round(mean, 4),
                    "z_score": round(float(z_scores.loc[idx]), 2),
                    "direction": "high" if z_scores.loc[idx] > 0 else "low",
                    "context": context or f"row={idx}",
                }
            )

    anomalies.sort(key=lambda item: abs(item["z_score"]), reverse=True)
    return anomalies[:12]


def profile_dataframe(name: str, df: pd.DataFrame) -> TableProfile:
    """Compute schema, summary stats, missingness, and anomalies for a DataFrame."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in df.columns if c not in numeric_cols]
    missing_counts = {col: int(df[col].isna().sum()) for col in df.columns}

    numeric_summary: dict[str, dict[str, float]] = {}
    for col in numeric_cols:
        s = df[col].dropna()
        if s.empty:
            continue
        numeric_summary[col] = {
            "mean": round(float(s.mean()), 4),
            "median": round(float(s.median()), 4),
            "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4),
            "sum": round(float(s.sum()), 4),
            "std": round(float(s.std(ddof=0)), 4),
        }

    anomalies = detect_numeric_anomalies(df)
    return TableProfile(
        name=name,
        row_count=int(len(df)),
        column_count=int(len(df.columns)),
        columns=list(df.columns),
        numeric_columns=numeric_cols,
        categorical_columns=categorical_cols,
        missing_counts=missing_counts,
        numeric_summary=numeric_summary,
        anomalies=anomalies,
    )


def dataframe_to_rag_chunks(name: str, df: pd.DataFrame, profile: TableProfile) -> list[DocumentChunk]:
    """Convert structured table profiles, group summaries, and anomalies into RAG chunks."""
    chunks: list[DocumentChunk] = []

    schema_lines = [
        f"Dataset '{name}' contains {profile.row_count} rows and {profile.column_count} columns.",
        f"Numeric columns: {', '.join(profile.numeric_columns) or 'none'}.",
        f"Categorical/Dimension columns: {', '.join(profile.categorical_columns) or 'none'}.",
    ]
    for col, stats in profile.numeric_summary.items():
        schema_lines.append(
            f"- {col}: sum={stats['sum']:,.2f}, mean={stats['mean']:,.2f}, "
            f"min={stats['min']:,.2f}, max={stats['max']:,.2f}"
        )

    chunks.append(
        DocumentChunk(
            chunk_id=f"{name}::profile",
            source=name,
            doc_type="data_profile",
            section="Dataset Schema & Summary",
            content="\n".join(schema_lines),
            metadata={"table_name": name},
        )
    )

    # Generate group-level data cards across key categorical dimensions
    key_metrics = profile.numeric_columns[:4]
    for cat_col in profile.categorical_columns[:4]:
        unique_vals = df[cat_col].dropna().nunique()
        if unique_vals == 0 or unique_vals > 25 or not key_metrics:
            continue
        grouped = df.groupby(cat_col, dropna=False)[key_metrics].agg(["mean", "sum"])
        lines = [f"Breakdown of '{name}' grouped by {cat_col}:"]
        for group_val, row in grouped.iterrows():
            parts = []
            for metric in key_metrics:
                parts.append(
                    f"{metric}(sum={row[(metric, 'sum')]:,.2f}, avg={row[(metric, 'mean')]:,.2f})"
                )
            lines.append(f"- {cat_col}={group_val}: " + "; ".join(parts))

        chunks.append(
            DocumentChunk(
                chunk_id=f"{name}::group_{cat_col}",
                source=name,
                doc_type="data_summary",
                section=f"Breakdown by {cat_col}",
                content="\n".join(lines),
                metadata={"table_name": name, "group_by": cat_col},
            )
        )

    if profile.anomalies:
        anomaly_lines = [f"Detected statistical outliers in '{name}' (|z| >= 2.0):"]
        for item in profile.anomalies[:8]:
            anomaly_lines.append(
                f"- {item['column']}={item['value']} ({item['direction']} vs mean {item['mean']}, "
                f"z={item['z_score']}) at [{item['context']}]"
            )
        chunks.append(
            DocumentChunk(
                chunk_id=f"{name}::anomalies",
                source=name,
                doc_type="data_summary",
                section="Statistical Anomalies",
                content="\n".join(anomaly_lines),
                metadata={"table_name": name},
            )
        )

    return chunks


def ingest_file(filename: str, content: bytes | BinaryIO) -> dict:
    """Ingest a file (CSV, JSON, PDF, MD, TXT) and return parsed artifacts."""
    raw_bytes = content if isinstance(content, (bytes, bytearray)) else content.read()
    ext = Path(filename).suffix.lower()

    if ext in SUPPORTED_TABLE_EXTS:
        df = read_table_bytes(filename, raw_bytes)
        profile = profile_dataframe(filename, df)
        chunks = dataframe_to_rag_chunks(filename, df, profile)
        return {"kind": "table", "name": filename, "dataframe": df, "profile": profile, "chunks": chunks}

    if ext in SUPPORTED_DOC_EXTS:
        text = read_document_bytes(filename, raw_bytes)
        chunks = chunk_text(text, source=filename, doc_type="document")
        return {"kind": "document", "name": filename, "text": text, "chunks": chunks}

    raise ValueError(
        f"Unsupported file type '{ext}'. Supported: "
        f"{', '.join(sorted(SUPPORTED_TABLE_EXTS | SUPPORTED_DOC_EXTS))}"
    )
