"""Command-line interface for running InsightRAG queries directly in the terminal."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from insightrag import InsightRAGPipeline, LLMConfig


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="InsightRAG CLI for Intelligent Data Analysis")
    parser.add_argument("query", help="Natural-language analytical question")
    parser.add_argument(
        "--data-dir",
        default=str(Path(__file__).parent / "data" / "sample"),
        help="Directory containing CSV, JSON, PDF, MD, or TXT files",
    )
    parser.add_argument("--provider", default=os.getenv("INSIGHTRAG_PROVIDER", "local"))
    parser.add_argument("--model", default="")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    provider = args.provider.lower()
    api_key = ""
    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY", "")
    elif provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "")

    config = LLMConfig(
        provider=provider,
        model=args.model or ("gemini-2.5-flash" if provider == "gemini" else "local-analytical"),
        api_key=api_key,
    )
    pipeline = InsightRAGPipeline(config=config)
    ingested = pipeline.ingest_directory(args.data_dir)
    print(f"Indexed {len(ingested)} files ({pipeline.retriever.chunk_count} chunks).")

    response = pipeline.ask(args.query, top_k=args.top_k)
    print(f"\n[{response.provider_used} | {response.model_used}]\n")
    print(response.answer)
    if response.citations:
        print("\nCitations:")
        for cite in response.citations:
            print(f" - {cite}")


if __name__ == "__main__":
    main()
