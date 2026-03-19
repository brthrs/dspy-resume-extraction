from __future__ import annotations

import base64
import logging
import os
import re
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".pptx", ".xlsx", ".csv", ".md", ".html", ".htm",
    ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp",
}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff", ".tif"}

DOCUMENTS_API_URL = "https://api.greenpt.ai/v1/tools/documents/convert/file"

_IMAGE_TAG_RE = re.compile(r"!\[Image\]\(data:image/[^)]+\)\s*", re.IGNORECASE)
_BLANK_LINES_RE = re.compile(r"\n{3,}")


def _strip_embedded_images(text: str) -> str:
    """Remove markdown image tags with embedded base64 data and collapse blank lines."""
    text = _IMAGE_TAG_RE.sub("", text)
    text = _BLANK_LINES_RE.sub("\n\n", text)
    return text


def _read_via_documents_api(path: Path, api_key: str) -> str:
    """Extract text using the GreenPT Documents API (OCR-capable)."""
    logger.info("Sending %s to GreenPT Documents API", path.name)

    form_data: dict[str, str] = {"to_formats": "text"}

    if path.suffix.lower() in IMAGE_EXTENSIONS:
        form_data["do_ocr"] = "true"
        form_data["ocr_engine"] = "tesseract"
        form_data["include_images"] = "false"

    with httpx.Client(timeout=120) as client:
        with open(path, "rb") as f:
            response = client.post(
                DOCUMENTS_API_URL,
                headers={"Authorization": f"Bearer {api_key}"},
                files={"files": (path.name, f)},
                data=form_data,
            )

    response.raise_for_status()
    data = response.json()

    if data.get("status") not in ("completed", "success"):
        errors = data.get("errors", [])
        msg = errors[0]["error_message"] if errors else "unknown error"
        raise RuntimeError(f"Documents API failed: {msg}")

    text = data.get("document", {}).get("text_content", "")
    if not text or not text.strip():
        raise ValueError(f"Documents API returned no text for: {path}")

    text = _strip_embedded_images(text)

    if not text.strip():
        raise ValueError(f"Documents API returned only images, no text for: {path}")

    logger.info("Extracted %d characters via Documents API", len(text))
    return text.strip()


def _read_via_vision(path: Path, api_key: str) -> str:
    """Fallback: use a vision-capable LLM to transcribe an image."""
    base_url = os.environ.get("OPENAI_BASE_URL")
    client = OpenAI(api_key=api_key, base_url=base_url)

    mime_map = {
        ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
        ".webp": "image/webp", ".gif": "image/gif",
        ".bmp": "image/bmp", ".tiff": "image/tiff", ".tif": "image/tiff",
    }
    mime = mime_map.get(path.suffix.lower(), "image/png")
    b64 = base64.b64encode(path.read_bytes()).decode()

    vision_model = os.environ.get("VISION_MODEL", "gemma-3-27b-it")
    logger.info("Falling back to vision model %s for: %s", vision_model, path.name)

    response = client.chat.completions.create(
        model=vision_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Transcribe ALL text content from this resume image exactly as it appears. "
                            "Preserve the structure with section headings. "
                            "Output only the transcribed text, nothing else."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{b64}"},
                    },
                ],
            }
        ],
        max_tokens=4096,
    )
    text = response.choices[0].message.content
    if not text or not text.strip():
        raise ValueError(f"Vision model returned no text for: {path}")

    logger.info("Extracted %d characters via vision model", len(text))
    return text.strip()


def read_resume(path: str | Path) -> str:
    """Extract text from a resume file.

    Tries the GreenPT Documents API first (handles PDFs, Office docs, images with OCR).
    Falls back to a vision model for images if the Documents API fails.
    """
    path = Path(path)
    if not path.exists():
        print(f"Error: file not found: {path}", file=sys.stderr)
        sys.exit(1)

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{suffix}'. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable is required")

    try:
        return _read_via_documents_api(path, api_key)
    except Exception as exc:
        logger.warning("Documents API failed: %s", exc)
        if suffix in IMAGE_EXTENSIONS:
            return _read_via_vision(path, api_key)
        raise
