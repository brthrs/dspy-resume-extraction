"""
Evaluation framework for resume extraction.

Compares predicted ResumeEntities against labeled ground truth using
per-field scoring and produces an aggregate 0.0-1.0 score.

CLI usage:
    python evaluate.py [--examples-dir examples/]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import dspy

from extract import build_extractor, configure_dspy
from models import ResumeEntities

logger = logging.getLogger(__name__)


def _normalize(s: str) -> str:
    return s.strip().lower()


def _f1_score(predicted: set[str], expected: set[str]) -> float:
    """Compute F1 between two sets of normalized strings."""
    if not expected and not predicted:
        return 1.0
    if not expected or not predicted:
        return 0.0
    matches = predicted & expected
    precision = len(matches) / len(predicted)
    recall = len(matches) / len(expected)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _score_string_lists(predicted: list[str], expected: list[str]) -> float:
    pred_set = {_normalize(s) for s in predicted}
    exp_set = {_normalize(s) for s in expected}
    return _f1_score(pred_set, exp_set)


def _score_work_experience(predicted: list[dict], expected: list[dict]) -> float:
    """Score work experience by matching on company+title pairs."""
    if not expected and not predicted:
        return 1.0
    if not expected or not predicted:
        return 0.0

    def _key(item: dict) -> str:
        return _normalize(f"{item.get('company', '')}|{item.get('title', '')}")

    pred_keys = {_key(w) for w in predicted}
    exp_keys = {_key(w) for w in expected}
    return _f1_score(pred_keys, exp_keys)


def _score_education(predicted: list[dict], expected: list[dict]) -> float:
    """Score education by matching on degree+institution pairs."""
    if not expected and not predicted:
        return 1.0
    if not expected or not predicted:
        return 0.0

    def _key(item: dict) -> str:
        return _normalize(f"{item.get('degree', '')}|{item.get('institution', '')}")

    pred_keys = {_key(e) for e in predicted}
    exp_keys = {_key(e) for e in expected}
    return _f1_score(pred_keys, exp_keys)


def _score_courses(predicted: list[dict], expected: list[dict]) -> float:
    if not expected and not predicted:
        return 1.0
    if not expected or not predicted:
        return 0.0

    pred_names = {_normalize(c.get("name", "")) for c in predicted}
    exp_names = {_normalize(c.get("name", "")) for c in expected}
    return _f1_score(pred_names, exp_names)


def extraction_metric(example: dspy.Example, prediction: dspy.Prediction, trace=None) -> float:
    """
    Compare a prediction against a labeled example.
    Returns a float between 0.0 and 1.0.

    Compatible with DSPy's optimizer metric interface.
    """
    expected: dict = example.entities
    if isinstance(expected, ResumeEntities):
        expected = expected.model_dump()

    predicted: dict = prediction.entities
    if isinstance(predicted, ResumeEntities):
        predicted = predicted.model_dump()

    scores = {
        "work_experience": _score_work_experience(
            predicted.get("work_experience", []),
            expected.get("work_experience", []),
        ),
        "education": _score_education(
            predicted.get("education", []),
            expected.get("education", []),
        ),
        "courses": _score_courses(
            predicted.get("courses", []),
            expected.get("courses", []),
        ),
        "skills": _score_string_lists(
            predicted.get("skills", []),
            expected.get("skills", []),
        ),
        "traits": _score_string_lists(
            predicted.get("traits", []),
            expected.get("traits", []),
        ),
        "hobbies": _score_string_lists(
            predicted.get("hobbies", []),
            expected.get("hobbies", []),
        ),
    }

    avg = sum(scores.values()) / len(scores)

    if trace is None:
        logger.debug("Per-field scores: %s -> avg=%.3f", scores, avg)

    return avg


def load_examples(examples_dir: str | Path) -> list[dspy.Example]:
    """Load labeled examples from a directory of JSON files."""
    examples_dir = Path(examples_dir)
    examples: list[dspy.Example] = []

    for json_file in sorted(examples_dir.glob("*.json")):
        data = json.loads(json_file.read_text(encoding="utf-8"))
        ex = dspy.Example(
            resume_text=data["resume_text"],
            entities=data["entities"],
        ).with_inputs("resume_text")
        examples.append(ex)
        logger.info("Loaded example: %s", json_file.name)

    return examples


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
        stream=sys.stderr,
    )

    parser = argparse.ArgumentParser(description="Evaluate resume extraction")
    parser.add_argument(
        "--examples-dir",
        default="examples",
        help="Directory containing labeled example JSON files",
    )
    args = parser.parse_args()

    examples = load_examples(args.examples_dir)
    if not examples:
        print("No examples found. Add JSON files to the examples/ directory.", file=sys.stderr)
        sys.exit(1)

    configure_dspy()
    extractor = build_extractor()

    scores: list[float] = []
    for i, example in enumerate(examples):
        prediction = extractor(resume_text=example.resume_text)
        score = extraction_metric(example, prediction)
        scores.append(score)
        print(f"Example {i + 1}: {score:.3f}", file=sys.stderr)

    aggregate = sum(scores) / len(scores)
    print(f"\nAggregate score: {aggregate:.3f} (n={len(scores)})", file=sys.stderr)
    print(json.dumps({"aggregate_score": aggregate, "per_example": scores}, indent=2))


if __name__ == "__main__":
    main()
