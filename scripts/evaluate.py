#!/usr/bin/env python3
"""
Evaluate the RAG pipeline on a JSON dataset.

Usage
  python scripts/evaluate.py --dataset evaluation_data/sample_eval.json
  python scripts/evaluate.py --dataset evaluation_data/sample_eval.json --ragas
  python scripts/evaluate.py --dataset evaluation_data/sample_eval.json --out reports/eval.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from project root without installing the package
sys.path.insert(0, str(Path(__file__).parent.parent))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline")
    parser.add_argument(
        "--dataset",
        default="evaluation_data/sample_eval.json",
        help="Path to the evaluation JSON file",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Path to save the JSON report (default: reports/eval_<timestamp>.json)",
    )
    parser.add_argument(
        "--ragas",
        action="store_true",
        help="Also run RAGAS LLM-judge metrics (requires DEEPSEEK_API_KEY)",
    )
    parser.add_argument(
        "--collection",
        default=None,
        help="ChromaDB collection name override",
    )
    args = parser.parse_args()

    # ── Load dataset ──────────────────────────────────────────────────────────
    from src.evaluation.dataset import load_dataset

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"Error: dataset file not found: {dataset_path}")
        sys.exit(1)

    cases = load_dataset(dataset_path)
    print(f"Loaded {len(cases)} evaluation cases from {dataset_path}")

    # ── Build retrieval pipeline ──────────────────────────────────────────────
    from src.core.settings import get_settings
    from src.vectorstore.chroma_store import collection_name_for
    from src.retrieval.pipeline import RetrievalPipeline
    from src.generation.rag_pipeline import GenerationService

    settings = get_settings()
    collection_name = args.collection or collection_name_for(
        settings.chunking, settings.embedding.model
    )

    retrieval_pipeline = RetrievalPipeline(
        collection_name=collection_name,
        retrieval_config=settings.retrieval,
        reranking_config=settings.reranking,
    )

    service = GenerationService(retrieval_pipeline=retrieval_pipeline)

    # ── Run evaluation ────────────────────────────────────────────────────────
    from src.evaluation.runner import EvaluationRunner

    runner = EvaluationRunner(
        generation_service=service,
        run_ragas=args.ragas,
    )
    report = runner.run(cases)
    report.print_summary()

    # ── Save report ───────────────────────────────────────────────────────────
    import datetime

    if args.out:
        out_path = Path(args.out)
    else:
        reports_dir = Path("reports")
        reports_dir.mkdir(exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = reports_dir / f"eval_{ts}.json"

    report.save_json(out_path)
    print(f"Report saved to {out_path}")


if __name__ == "__main__":
    main()
