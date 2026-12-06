# InsightRAG: A Retrieval-Augmented Generative AI System for Intelligent Data Analysis
**Live Demo:** [Launch InsightRAG Web App](https://4nxyxcrrezra7rb8hdtmvn.streamlit.app/)

**InsightRAG** is an end-to-end Retrieval-Augmented Generative AI (RAG) application that unifies **structured tabular data analysis** (CSV, JSON) with **unstructured document intelligence** (PDF, Markdown, TXT).

Instead of treating tables and documents separately, InsightRAG profiles datasets into searchable statistical data cards, executes safe query-driven Pandas analytics with interactive Plotly charts, retrieves qualitative business context using a hybrid lexical + vector retriever, and synthesizes citation-grounded executive insights.

---

## Key Features

- **Multi-Modal Ingestion (`insightrag/ingestion.py`)**
  - **Structured Data (`.csv`, `.json`)**: Automatically profiles schemas, computes summary statistics, derives KPIs (`gross_margin_pct`, `marketing_efficiency`), detects statistical anomalies (`|z| >= 2.0`), and creates searchable natural-language data cards.
  - **Unstructured Knowledge (`.pdf`, `.md`, `.txt`)**: Extracts text and performs heading-aware overlapping chunking with source and section metadata.
- **Hybrid RAG Retrieval (`insightrag/retriever.py`)**
  - Combines TF-IDF (1–2 n-gram) similarity, token-overlap boosting, and optional dense vector embeddings (Gemini `text-embedding-004`, OpenAI `text-embedding-3-small`, or Ollama `nomic-embed-text`).
- **Safe Intelligent Data Analyzer (`insightrag/analyzer.py`)**
  - Translates analytical questions (or optional LLM-planned JSON query specs) into deterministic Pandas operations: aggregations, time-series trends, correlation matrices, and anomaly detection—paired with interactive **Plotly** charts.
- **Flexible Generative Backends (`insightrag/generator.py`)**
  - **Local Analytical Mode (default)**: Runs 100% offline without an API key, producing grounded answers from computed statistics and top retrieved citations.
  - **Google Gemini** (`google-genai`), **OpenAI**, and **Ollama** local models supported out-of-the-box.
- **Interactive Streamlit Dashboard (`app.py`) & CLI (`cli.py`)**
  - Three dedicated views: *RAG Copilot & Analysis*, *Data Explorer*, and *Knowledge Base & Chunks Debugger*.

---

## Project Structure

```text
InsightRAG/
├── app.py                          # Streamlit web application
├── cli.py                          # Terminal CLI runner
├── requirements.txt                # Python dependencies
├── .env.example                    # Optional LLM provider environment template
├── data/sample/
│   ├── sales_performance_2025.csv  # Sample FY25 regional/segment SaaS KPIs
│   ├── customer_feedback_summary.md# Qualitative root-cause & field findings
│   └── kpi_playbook.txt            # KPI thresholds & strategic targets
├── insightrag/
│   ├── __init__.py
│   ├── models.py                   # Core dataclasses
│   ├── ingestion.py                # Multi-modal parser, profiler & chunker
│   ├── retriever.py                # Hybrid TF-IDF + dense embedding retriever
│   ├── analyzer.py                 # Safe Pandas analytics & Plotly chart builder
│   ├── generator.py                # LLM planner/synthesizer & offline RAG fallback
│   └── pipeline.py                 # End-to-end InsightRAGPipeline orchestrator
└── tests/
    └── test_insightrag.py          # Pytest unit & integration suite
```

---

## Quick Start

### 1. Activate the Virtual Environment
```powershell
cd C:\Users\pooja\.gemini\antigravity\scratch\InsightRAG
.\.venv\Scripts\Activate.ps1
```

### 2. Run the Web Application
```powershell
streamlit run app.py
```
The app pre-loads the sample dataset and business knowledge base so you can start asking cross-modal questions immediately (even without an API key). To enable Gemini, OpenAI, or Ollama, select the provider in the sidebar or copy `.env.example` to `.env` and add your key.

### 3. Run via CLI
```powershell
python cli.py "Why did Europe Enterprise churn spike in 2025 and how does it compare to KPI targets?"
```

### 4. Run Tests
```powershell
pytest -v
```
