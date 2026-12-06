"""InsightRAG Streamlit Application: Retrieval-Augmented Generative AI for Intelligent Data Analysis."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from insightrag import InsightRAGPipeline, LLMConfig
from insightrag.analyzer import DataAnalyzer

load_dotenv()

SAMPLE_DIR = Path(__file__).parent / "data" / "sample"

st.set_page_config(
    page_title="InsightRAG | Intelligent Data Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_state() -> None:
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = InsightRAGPipeline()
        if SAMPLE_DIR.exists():
            st.session_state.pipeline.ingest_directory(SAMPLE_DIR)
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def _default_model_for(provider: str) -> str:
    if provider == "gemini":
        return os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    if provider == "openai":
        return os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    if provider == "ollama":
        return os.getenv("OLLAMA_MODEL", "llama3.2")
    return "local-analytical"


def _render_sidebar(pipeline: InsightRAGPipeline) -> int:
    with st.sidebar:
        st.title("📊 InsightRAG")
        st.caption("Retrieval-Augmented Generative AI for Intelligent Data Analysis")

        st.subheader("1. Generative AI Engine")
        providers = ["local", "gemini", "openai", "ollama"]
        default_provider = os.getenv("INSIGHTRAG_PROVIDER", "local").lower()
        default_idx = providers.index(default_provider) if default_provider in providers else 0

        provider = st.selectbox(
            "LLM Provider",
            options=providers,
            index=default_idx,
            help="'local' runs offline using hybrid RAG + Pandas synthesis without an API key.",
        )

        api_key = ""
        base_url = ""
        model = _default_model_for(provider)

        if provider == "gemini":
            api_key = st.text_input(
                "Gemini API Key",
                value=os.getenv("GEMINI_API_KEY", ""),
                type="password",
            )
            model = st.text_input("Gemini Model", value=model)
        elif provider == "openai":
            api_key = st.text_input(
                "OpenAI API Key",
                value=os.getenv("OPENAI_API_KEY", ""),
                type="password",
            )
            base_url = st.text_input("Base URL (optional)", value=os.getenv("OPENAI_BASE_URL", ""))
            model = st.text_input("OpenAI Model", value=model)
        elif provider == "ollama":
            base_url = st.text_input(
                "Ollama Base URL",
                value=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            )
            model = st.text_input("Ollama Model", value=model)

        use_dense = st.checkbox(
            "Enable Dense API Embeddings",
            value=False,
            disabled=(provider == "local"),
            help="Combines TF-IDF lexical retrieval with Gemini/OpenAI/Ollama vector embeddings.",
        )
        top_k = st.slider("Retrieved Chunks (Top-K)", min_value=2, max_value=10, value=5)

        pipeline.update_config(
            LLMConfig(
                provider=provider,
                model=model,
                api_key=api_key,
                base_url=base_url,
                use_dense_embeddings=use_dense,
            )
        )

        st.divider()
        st.subheader("2. Data & Knowledge Base")
        uploads = st.file_uploader(
            "Upload CSV, JSON, PDF, MD, or TXT",
            type=["csv", "json", "pdf", "md", "txt"],
            accept_multiple_files=True,
        )
        if uploads and st.button("Ingest Uploaded Files", width="stretch", type="primary"):
            ingested = []
            for file in uploads:
                try:
                    res = pipeline.ingest_upload(file.name, file.getvalue())
                    ingested.append(f"{res['name']} ({res['chunks_added']} chunks)")
                except Exception as exc:
                    st.error(f"Failed to ingest {file.name}: {exc}")
            if ingested:
                st.success("Ingested: " + ", ".join(ingested))

        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Load Sample", width="stretch"):
                results = pipeline.ingest_directory(SAMPLE_DIR)
                st.success(f"Loaded {len(results)} sample files.")
        with col_b:
            if st.button("Reset Index", width="stretch"):
                pipeline.reset()
                st.session_state.messages = []
                st.info("Knowledge base cleared.")

        st.divider()
        st.subheader("Index Status")
        m1, m2, m3 = st.columns(3)
        m1.metric("Tables", len(pipeline.tables))
        m2.metric("Docs", len(pipeline.documents))
        m3.metric("Chunks", pipeline.retriever.chunk_count)

        if pipeline.tables or pipeline.documents:
            with st.expander("Indexed Sources"):
                for t_name, df in pipeline.tables.items():
                    st.write(f"• `{t_name}` ({len(df)} rows × {len(df.columns)} cols)")
                for d_name in pipeline.documents:
                    st.write(f"• `{d_name}` (document)")

    return top_k


def _render_chat_tab(pipeline: InsightRAGPipeline, top_k: int) -> None:
    st.markdown("### Ask Questions Across Your Data & Documents")
    st.caption(
        "InsightRAG combines structured Pandas computation, anomaly detection, and hybrid RAG retrieval "
        "to answer quantitative and qualitative questions with citations."
    )

    sample_prompts = [
        "Why did Europe Enterprise churn spike in 2025 and how does it compare to KPI targets?",
        "Show the revenue trend over quarter by region.",
        "Which region has the highest NPS score and why did APAC grow?",
        "What correlations exist between revenue, marketing spend, and churn?",
    ]
    cols = st.columns(len(sample_prompts))
    for i, prompt_text in enumerate(sample_prompts):
        if cols[i].button(prompt_text, key=f"sample_q_{i}", width="stretch"):
            st.session_state.pending_prompt = prompt_text

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("figure") is not None:
                st.plotly_chart(msg["figure"], width="stretch")
            if msg.get("records"):
                with st.expander("Computed Data Table"):
                    st.dataframe(pd.DataFrame(msg["records"]), width="stretch")
            if msg.get("retrieved"):
                with st.expander(f"Retrieved RAG Evidence ({len(msg['retrieved'])} chunks)"):
                    for item in msg["retrieved"]:
                        c = item.chunk
                        st.markdown(
                            f"**`{c.source}` · {c.section}** (`{c.doc_type}` | "
                            f"score=`{item.score:.3f}`, lexical=`{item.lexical_score:.3f}`, "
                            f"dense=`{item.dense_score:.3f}`)"
                        )
                        st.caption(c.content[:500] + ("..." if len(c.content) > 500 else ""))

    user_input = st.chat_input("Ask InsightRAG about trends, anomalies, KPIs, or documents...")
    prompt = user_input or st.session_state.pending_prompt
    if prompt:
        st.session_state.pending_prompt = None
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving context and analyzing data..."):
                history = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages[:-1]
                ]
                response = pipeline.ask(prompt, top_k=top_k, chat_history=history)

            st.markdown(response.answer)
            st.caption(f"Engine: `{response.provider_used}` · Model: `{response.model_used}`")

            fig = response.analysis.figure if response.analysis else None
            records = response.analysis.result_records if response.analysis else []

            if fig is not None:
                st.plotly_chart(fig, width="stretch")
            if records:
                with st.expander("Computed Data Table"):
                    st.dataframe(pd.DataFrame(records), width="stretch")
            if response.retrieved_chunks:
                with st.expander(f"Retrieved RAG Evidence ({len(response.retrieved_chunks)} chunks)"):
                    for item in response.retrieved_chunks:
                        c = item.chunk
                        st.markdown(
                            f"**`{c.source}` · {c.section}** (`{c.doc_type}` | "
                            f"score=`{item.score:.3f}`, lexical=`{item.lexical_score:.3f}`, "
                            f"dense=`{item.dense_score:.3f}`)"
                        )
                        st.caption(c.content[:500] + ("..." if len(c.content) > 500 else ""))

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": response.answer,
                "figure": fig,
                "records": records,
                "retrieved": response.retrieved_chunks,
            }
        )


def _render_explorer_tab(pipeline: InsightRAGPipeline) -> None:
    st.markdown("### Intelligent Data Explorer & Anomaly Profiler")
    if not pipeline.tables:
        st.info("Upload a CSV or JSON dataset (or load the sample dataset) to explore tables.")
        return

    selected_table = st.selectbox("Select Dataset", options=list(pipeline.tables.keys()))
    df = pipeline.tables[selected_table]
    profile = pipeline.profiles[selected_table]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{profile.row_count:,}")
    c2.metric("Columns", profile.column_count)
    c3.metric("Missing Cells", sum(profile.missing_counts.values()))
    c4.metric("Anomalies (|z| ≥ 2.0)", len(profile.anomalies))

    figs = DataAnalyzer.build_overview_figures(df, selected_table)
    if figs:
        chart_cols = st.columns(len(figs))
        for col, fig in zip(chart_cols, figs):
            col.plotly_chart(fig, width="stretch")

    if profile.anomalies:
        st.subheader("Detected Statistical Anomalies")
        st.dataframe(pd.DataFrame(profile.anomalies), width="stretch")

    col_left, col_right = st.columns([1, 1])
    with col_left:
        st.subheader("Numeric Summary")
        if profile.numeric_summary:
            st.dataframe(pd.DataFrame(profile.numeric_summary).T, width="stretch")
        else:
            st.caption("No numeric columns detected.")
    with col_right:
        st.subheader("Dataset Preview")
        st.dataframe(df.head(50), width="stretch")


def _render_rag_inspector_tab(pipeline: InsightRAGPipeline) -> None:
    st.markdown("### Hybrid RAG Knowledge Index & Retrieval Debugger")
    chunks = pipeline.retriever.chunks
    if not chunks:
        st.info("No chunks indexed yet.")
        return

    test_query = st.text_input(
        "Test Hybrid Retrieval Query",
        placeholder="e.g., Frankfurt GDPR audit delay or churn critical alert",
    )
    if test_query:
        hits = pipeline.retriever.retrieve(test_query, top_k=5)
        for rank, hit in enumerate(hits, start=1):
            st.markdown(
                f"**#{rank} `{hit.chunk.source}` · {hit.chunk.section}** "
                f"(hybrid=`{hit.score:.3f}`, lexical=`{hit.lexical_score:.3f}`, dense=`{hit.dense_score:.3f}`)"
            )
            st.code(hit.chunk.content, language="markdown")

    st.divider()
    st.subheader(f"All Indexed Chunks ({len(chunks)})")
    source_filter = st.multiselect(
        "Filter by Source",
        options=sorted({c.source for c in chunks}),
        default=sorted({c.source for c in chunks}),
    )
    for chunk in chunks:
        if chunk.source not in source_filter:
            continue
        with st.expander(f"[{chunk.doc_type}] {chunk.source} — {chunk.section} ({chunk.chunk_id})"):
            st.text(chunk.content)


def main() -> None:
    _init_state()
    pipeline: InsightRAGPipeline = st.session_state.pipeline
    top_k = _render_sidebar(pipeline)

    tab_chat, tab_explorer, tab_rag = st.tabs(
        ["💬 RAG Copilot & Analysis", "📈 Data Explorer", "🧩 Knowledge Base & Chunks"]
    )
    with tab_chat:
        _render_chat_tab(pipeline, top_k)
    with tab_explorer:
        _render_explorer_tab(pipeline)
    with tab_rag:
        _render_rag_inspector_tab(pipeline)


if __name__ == "__main__":
    main()
