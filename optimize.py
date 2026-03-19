"""
Optimize the resume extraction prompt using DSPy's BootstrapFewShot.

Loads labeled examples from examples/, splits into train/val,
runs the optimizer, and saves the result to optimized_extractor.json.

CLI usage:
    python optimize.py [--examples-dir examples/] [--optimizer bootstrap|mipro]
"""
from __future__ import annotations

import argparse
import logging
import sys

import dspy

from evaluate import extraction_metric, load_examples
from extract import OPTIMIZED_PROGRAM_PATH, ResumeExtraction, configure_dspy

logger = logging.getLogger(__name__)


def split_train_val(
    examples: list[dspy.Example], val_ratio: float = 0.3
) -> tuple[list[dspy.Example], list[dspy.Example]]:
    """Split examples into train and validation sets."""
    split_idx = max(1, int(len(examples) * (1 - val_ratio)))
    return examples[:split_idx], examples[split_idx:]


def run_evaluation(
    extractor: dspy.Module, examples: list[dspy.Example], label: str
) -> float:
    """Run the extractor on examples and return the aggregate score."""
    scores: list[float] = []
    for example in examples:
        prediction = extractor(resume_text=example.resume_text)
        score = extraction_metric(example, prediction)
        scores.append(score)
    avg = sum(scores) / len(scores) if scores else 0.0
    logger.info("%s score: %.3f (n=%d)", label, avg, len(scores))
    return avg


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
        stream=sys.stderr,
    )

    parser = argparse.ArgumentParser(description="Optimize resume extraction prompts")
    parser.add_argument(
        "--examples-dir",
        default="examples",
        help="Directory containing labeled example JSON files",
    )
    parser.add_argument(
        "--optimizer",
        choices=["bootstrap", "mipro"],
        default="bootstrap",
        help="Optimizer to use (default: bootstrap)",
    )
    args = parser.parse_args()

    examples = load_examples(args.examples_dir)
    if len(examples) < 2:
        print(
            f"Need at least 2 labeled examples to optimize, found {len(examples)}. "
            "Add more JSON files to the examples/ directory.",
            file=sys.stderr,
        )
        sys.exit(1)

    configure_dspy()

    train, val = split_train_val(examples)
    logger.info("Train: %d examples, Val: %d examples", len(train), len(val))

    baseline = dspy.ChainOfThought(ResumeExtraction)

    logger.info("--- Baseline evaluation ---")
    baseline_score = run_evaluation(baseline, val, "Baseline")

    logger.info("--- Running %s optimizer ---", args.optimizer)
    if args.optimizer == "mipro":
        optimizer = dspy.MIPROv2(metric=extraction_metric, auto="medium")
        optimized = optimizer.compile(baseline, trainset=train, valset=val)
    else:
        optimizer = dspy.BootstrapFewShot(
            metric=extraction_metric,
            max_bootstrapped_demos=3,
            max_labeled_demos=3,
        )
        optimized = optimizer.compile(baseline, trainset=train)

    logger.info("--- Optimized evaluation ---")
    optimized_score = run_evaluation(optimized, val, "Optimized")

    logger.info(
        "Score change: %.3f -> %.3f (%+.3f)",
        baseline_score,
        optimized_score,
        optimized_score - baseline_score,
    )

    optimized.save(str(OPTIMIZED_PROGRAM_PATH))
    logger.info("Saved optimized program to %s", OPTIMIZED_PROGRAM_PATH)
    print(
        f"Optimization complete. Baseline: {baseline_score:.3f}, "
        f"Optimized: {optimized_score:.3f}. "
        f"Saved to {OPTIMIZED_PROGRAM_PATH}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
