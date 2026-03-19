"""
Resume entity extraction using DSPy.

CLI usage:
    python extract.py <path_to_resume.pdf|png|jpg>

Outputs clean JSON to stdout. All logs go to stderr.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

import dspy
from dotenv import load_dotenv

load_dotenv()

from models import ResumeEntities
from reader import read_resume

logger = logging.getLogger(__name__)

OPTIMIZED_PROGRAM_PATH = Path(__file__).parent / "optimized_extractor.json"


class ResumeExtraction(dspy.Signature):
    """Extract structured professional entities from a Dutch resume.

    Extract ONLY: work experience, education, courses, skills, personal traits,
    and hobbies/interests.

    Do NOT extract personal information such as name, address, phone number,
    email, date of birth, or website.
    """

    resume_text: str = dspy.InputField(desc="Full text content of the resume")
    entities: ResumeEntities = dspy.OutputField(
        desc="Extracted professional entities from the resume"
    )


def build_extractor() -> dspy.Module:
    """Build the extraction module, loading an optimized version if available."""
    extractor = dspy.ChainOfThought(ResumeExtraction)
    if OPTIMIZED_PROGRAM_PATH.exists():
        logger.info("Loading optimized program from %s", OPTIMIZED_PROGRAM_PATH)
        extractor.load(str(OPTIMIZED_PROGRAM_PATH))
    return extractor


def configure_dspy() -> None:
    """Configure DSPy with OpenAI and JSONAdapter."""
    model = os.environ.get("DSPY_MODEL", "openai/green-l")
    lm = dspy.LM(
        model,
        api_base=os.environ.get("OPENAI_BASE_URL"),
        api_key=os.environ.get("OPENAI_API_KEY"),
    )
    dspy.configure(lm=lm, adapter=dspy.JSONAdapter())


def extract_resume(path: str | Path) -> ResumeEntities:
    """Extract entities from a resume file. Importable for programmatic use."""
    configure_dspy()
    resume_text = read_resume(path)
    extractor = build_extractor()
    prediction = extractor(resume_text=resume_text)
    return prediction.entities


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
        stream=sys.stderr,
    )

    if len(sys.argv) != 2:
        print("Usage: python extract.py <resume_file>", file=sys.stderr)
        sys.exit(1)

    resume_path = sys.argv[1]
    entities = extract_resume(resume_path)
    print(json.dumps(entities.model_dump(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
