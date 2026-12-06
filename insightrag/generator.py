"""Generative AI synthesis, optional LLM query planning, and embedding adapters."""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Optional

import numpy as np

from insightrag.models import AnalysisResult, LLMConfig, RetrievedChunk, TableProfile


def make_embed_fn(config: LLMConfig) -> Optional[Callable[[list[str]], np.ndarray]]:
    """Create a dense embedding callback when configured with Gemini or OpenAI credentials."""
    if not config.use_dense_embeddings:
        return None

    provider = config.provider.lower()
    if provider == "gemini" and config.api_key:
        from google import genai

        client = genai.Client(api_key=config.api_key)

        def _gemini_embed(texts: list[str]) -> np.ndarray:
            resp = client.models.embed_content(model="text-embedding-004", contents=texts)
            vectors = [item.values for item in resp.embeddings]
            return np.asarray(vectors, dtype=float)

        return _gemini_embed

    if provider in {"openai", "ollama"} and (config.api_key or provider == "ollama"):
        from openai import OpenAI

        api_key = config.api_key or "ollama"
        base_url = config.base_url or ("http://localhost:11434/v1" if provider == "ollama" else None)
        client = OpenAI(api_key=api_key, base_url=base_url)
        embed_model = "nomic-embed-text" if provider == "ollama" else "text-embedding-3-small"

        def _openai_embed(texts: list[str]) -> np.ndarray:
            resp = client.embeddings.create(model=embed_model, input=texts)
            return np.asarray([d.embedding for d in resp.data], dtype=float)

        return _openai_embed

    return None


class InsightGenerator:
    """Synthesizes grounded answers from retrieved RAG chunks and structured data analysis."""

    def plan_analysis(
        self,
        query: str,
        profiles: dict[str, TableProfile],
        config: LLMConfig,
    ) -> Optional[dict[str, Any]]:
        """Optionally ask an external LLM to map a natural-language query to safe structured parameters."""
        if not profiles or config.provider.lower() == "local":
            return None
        if config.provider.lower() in {"gemini", "openai"} and not config.api_key:
            return None

        schema_desc = []
        for name, prof in profiles.items():
            schema_desc.append(
                f"- Table '{name}': numeric={prof.numeric_columns}, categorical={prof.categorical_columns}"
            )

        planner_prompt = (
            "You are a data query planner. Given the user question and table schemas, "
            "output ONLY valid JSON with keys: table_name, operation (one of aggregate, trend, "
            "correlation, anomalies), metric (exact column name or gross_margin_pct/marketing_efficiency), "
            "group_by (exact categorical column or null), filters (dict of column->list of values or {}).\n\n"
            f"Schemas:\n{chr(10).join(schema_desc)}\n\nQuestion: {query}"
        )
        try:
            raw = self._call_llm(planner_prompt, config, temperature=0.0)
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if not match:
                return None
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None

    def generate_answer(
        self,
        query: str,
        retrieved: list[RetrievedChunk],
        analysis: Optional[AnalysisResult],
        config: LLMConfig,
        chat_history: Optional[list[dict[str, str]]] = None,
    ) -> tuple[str, str, str]:
        """Generate a grounded response and return (answer, provider_used, model_used)."""
        provider = config.provider.lower()
        can_call_external = (
            (provider == "gemini" and bool(config.api_key))
            or (provider == "openai" and bool(config.api_key))
            or (provider == "ollama")
        )

        if can_call_external:
            prompt = self._build_rag_prompt(query, retrieved, analysis, chat_history)
            try:
                text = self._call_llm(prompt, config, temperature=config.temperature)
                if text.strip():
                    return text.strip(), provider, config.model
            except Exception as exc:
                fallback = self._local_synthesis(query, retrieved, analysis)
                note = (
                    f"> **Note:** External `{provider}` call failed (`{exc}`). "
                    "Showing grounded Local Analytical Mode synthesis instead.\n\n"
                )
                return note + fallback, "local-fallback", "local-analytical"

        answer = self._local_synthesis(query, retrieved, analysis)
        return answer, "local", "local-analytical"

    def _build_rag_prompt(
        self,
        query: str,
        retrieved: list[RetrievedChunk],
        analysis: Optional[AnalysisResult],
        chat_history: Optional[list[dict[str, str]]],
    ) -> str:
        context_blocks = []
        for idx, item in enumerate(retrieved, start=1):
            c = item.chunk
            context_blocks.append(
                f"[Source {idx}: {c.source} | Section: {c.section} | Type: {c.doc_type} | Score: {item.score}]\n"
                f"{c.content}"
            )

        data_block = analysis.summary_text if analysis else "No structured table analysis was computed."
        history_block = ""
        if chat_history:
            recent = chat_history[-4:]
            history_block = "\n".join(f"{m['role'].title()}: {m['content']}" for m in recent)

        return f"""You are InsightRAG, an AI Data Analyst and Retrieval-Augmented Intelligence Copilot.
Answer the user's question accurately using ONLY the grounded evidence below (computed Pandas statistics + retrieved knowledge base chunks).

Rules:
1. Synthesize quantitative metrics from the Computed Data Analysis with qualitative explanations/benchmarks from the Retrieved Context.
2. Cite sources inline using `[Source: filename | Section]`.
3. Highlight anomalies, KPI risks, and concrete recommendations when relevant.
4. Never fabricate numbers or facts not present in the evidence.

### Recent Conversation
{history_block or "None"}

### Computed Data Analysis (Structured Engine)
{data_block}

### Retrieved Knowledge Base Context (Hybrid RAG)
{chr(10).join(context_blocks) if context_blocks else "No retrieved chunks."}

### User Question
{query}

Provide a clear, well-structured executive answer with bullet points and inline citations."""

    def _call_llm(self, prompt: str, config: LLMConfig, temperature: float) -> str:
        provider = config.provider.lower()
        if provider == "gemini":
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=config.api_key)
            resp = client.models.generate_content(
                model=config.model or "gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(temperature=temperature),
            )
            return resp.text or ""

        if provider in {"openai", "ollama"}:
            from openai import OpenAI

            api_key = config.api_key or "ollama"
            base_url = config.base_url or (
                "http://localhost:11434/v1" if provider == "ollama" else None
            )
            client = OpenAI(api_key=api_key, base_url=base_url)
            resp = client.chat.completions.create(
                model=config.model or ("llama3.2" if provider == "ollama" else "gpt-4o-mini"),
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
            )
            return resp.choices[0].message.content or ""

        raise ValueError(f"Unsupported LLM provider: {provider}")

    def _local_synthesis(
        self,
        query: str,
        retrieved: list[RetrievedChunk],
        analysis: Optional[AnalysisResult],
    ) -> str:
        """Deterministic, citation-grounded synthesis when running in offline/local mode."""
        sections: list[str] = [f"### InsightRAG Analytical Synthesis\n**Query:** *{query}*"]

        if analysis and analysis.summary_text:
            sections.append(
                f"#### Quantitative Findings (`{analysis.table_name}`)\n{analysis.summary_text}"
            )

        doc_chunks = [r for r in retrieved if r.chunk.doc_type == "document"]
        data_chunks = [r for r in retrieved if r.chunk.doc_type != "document"]

        if doc_chunks:
            doc_lines = ["#### Retrieved Qualitative & Policy Context"]
            for item in doc_chunks[:3]:
                snippet = self._extract_relevant_sentences(query, item.chunk.content, max_chars=360)
                doc_lines.append(
                    f"- **[Source: {item.chunk.source} | {item.chunk.section}]** (score {item.score:.2f}): {snippet}"
                )
            sections.append("\n".join(doc_lines))

        if data_chunks and not analysis:
            data_lines = ["#### Retrieved Data Summaries"]
            for item in data_chunks[:2]:
                data_lines.append(
                    f"- **[Source: {item.chunk.source} | {item.chunk.section}]**: {item.chunk.content[:320]}"
                )
            sections.append("\n".join(data_lines))

        if analysis and analysis.anomalies:
            top_anom = analysis.anomalies[0]
            sections.append(
                "#### Key Anomaly Signal\n"
                f"- Highest statistical deviation: `{top_anom['column']} = {top_anom['value']}` "
                f"({top_anom['direction']} vs mean `{top_anom['mean']}`, z-score `{top_anom['z_score']}`) "
                f"at `{top_anom['context']}`."
            )

        if not retrieved and not analysis:
            sections.append(
                "No datasets or documents are currently indexed. Upload CSV/JSON data or PDF/Markdown/TXT "
                "documents (or load the built-in sample knowledge base) to begin."
            )

        return "\n\n".join(sections)

    @staticmethod
    def _extract_relevant_sentences(query: str, text: str, max_chars: int = 360) -> str:
        """Pick sentences from a chunk with the highest keyword overlap to the query."""
        q_tokens = set(re.findall(r"[a-z0-9_]+", query.lower()))
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
        if not sentences:
            return text[:max_chars]

        scored = []
        for idx, sent in enumerate(sentences):
            s_tokens = set(re.findall(r"[a-z0-9_]+", sent.lower()))
            overlap = len(q_tokens & s_tokens)
            scored.append((overlap, -idx, sent))
        scored.sort(reverse=True)

        selected: list[str] = []
        total_len = 0
        for _, _, sent in scored:
            if total_len + len(sent) > max_chars and selected:
                break
            selected.append(sent)
            total_len += len(sent) + 1

        return " ".join(selected)
