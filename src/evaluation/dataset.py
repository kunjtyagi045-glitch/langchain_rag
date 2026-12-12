"""
Evaluation dataset — load and validate golden QA pairs.

Each EvalCase pairs a question with a ground-truth answer.
Optional doc_ids let the retrieval evaluator check whether the right
documents were retrieved.

File format (JSON array):
[
  {
    "question": "What is RAG?",
    "ground_truth": "RAG stands for Retrieval Augmented Generation...",
    "doc_ids": ["optional-doc-uuid"]
  },
  ...
]
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class EvalCase:
    question: str
    ground_truth: str
    doc_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "ground_truth": self.ground_truth,
            "doc_ids": self.doc_ids,
        }


def load_dataset(path: str | Path) -> list[EvalCase]:
    """Load evaluation cases from a JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array in {path}")
    cases = []
    for i, item in enumerate(data):
        if "question" not in item or "ground_truth" not in item:
            raise ValueError(f"Item {i} missing 'question' or 'ground_truth'")
        cases.append(
            EvalCase(
                question=item["question"],
                ground_truth=item["ground_truth"],
                doc_ids=item.get("doc_ids", []),
            )
        )
    return cases


def save_dataset(path: str | Path, cases: list[EvalCase]) -> None:
    """Write evaluation cases to a JSON file."""
    Path(path).write_text(
        json.dumps([c.to_dict() for c in cases], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
