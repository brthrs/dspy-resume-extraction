# DSPy Dutch Resume Entity Extraction

Extract structured professional entities from Dutch resumes using [DSPy](https://dspy.ai/) and [GreenPT](https://greenpt.ai/). Supports PDF, Office documents, and images.

Extracts: **work experience**, **education**, **courses**, **skills**, **traits**, and **hobbies**.
Does *not* extract personal info (name, address, phone, email, date of birth).

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your GreenPT API key
python extract.py resume.pdf
```

## Configuration

Copy `.env.example` to `.env` and fill in your credentials:

```env
OPENAI_API_KEY=sk-...              # GreenPT API key
OPENAI_BASE_URL=https://api.greenpt.ai/v1
DSPY_MODEL=openai/llama-3.3-70b-instruct  # LLM for entity extraction
VISION_MODEL=gemma-3-27b-it               # Fallback vision model for images
```

The `DSPY_MODEL` and `VISION_MODEL` can be any model available on GreenPT. Use `VISION_MODEL` only as a fallback -- images are primarily processed via the [GreenPT Documents API](https://docs.greenpt.ai/api/documents) with tesseract OCR.

## Supported File Formats

| Category | Extensions |
|---|---|
| Documents | `.pdf`, `.docx`, `.pptx`, `.xlsx`, `.csv`, `.html` |
| Images | `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tiff` |

Documents are processed by the GreenPT Documents API. Images use tesseract OCR via the same API, with a vision model fallback if the API fails.

## Usage

### CLI

```bash
# From a PDF
python extract.py path/to/resume.pdf

# From a Word document
python extract.py path/to/resume.docx

# From an image (uses GreenPT Documents API with tesseract OCR)
python extract.py path/to/resume.png
```

Output is clean JSON to stdout. Logs go to stderr.

### Python

```python
from extract import extract_resume

entities = extract_resume("resume.pdf")
print(entities.work_experience)
print(entities.education)
```

### Node.js / TypeScript

The extractor outputs clean JSON to stdout, so you can call it as a subprocess from any Node.js or TypeScript app.

```typescript
import { execFile } from "child_process";
import { promisify } from "util";
import { resolve } from "path";

const execFileAsync = promisify(execFile);

interface Education {
  degree: string;
  institution: string;
  start_date: string | null;
  end_date: string | null;
  completed: boolean;
}

interface Course {
  name: string;
  year: string | null;
  completed: boolean;
}

interface WorkExperience {
  title: string;
  company: string;
  start_date: string | null;
  end_date: string | null;
  description: string | null;
  responsibilities: string[];
}

interface ResumeEntities {
  education: Education[];
  courses: Course[];
  work_experience: WorkExperience[];
  skills: string[];
  traits: string[];
  hobbies: string[];
}

const EXTRACT_SCRIPT = resolve(__dirname, "../dspy-resume-extraction/extract.py");

async function extractResume(resumePath: string): Promise<ResumeEntities> {
  const { stdout, stderr } = await execFileAsync("python", [
    EXTRACT_SCRIPT,
    resumePath,
  ]);

  if (stderr) {
    console.error(stderr); // logs from the Python script
  }

  return JSON.parse(stdout) as ResumeEntities;
}

// Usage
const entities = await extractResume("/path/to/resume.pdf");
console.log(entities.work_experience);
console.log(entities.education);
```

Adjust `EXTRACT_SCRIPT` to point to wherever you cloned this repo. The Python process reads its `.env` file automatically, so no need to pass API keys from the Node side.

## Output Schema

```json
{
  "education": [
    {
      "degree": "Fitnesstrainer B",
      "institution": "Sport & People, Rotterdam",
      "start_date": "mrt 2017",
      "end_date": "aug 2017",
      "completed": true
    }
  ],
  "courses": [
    {
      "name": "Masterclass Intermittent fasting",
      "year": "2018",
      "completed": true
    }
  ],
  "work_experience": [
    {
      "title": "Allround personal trainer",
      "company": "PowerFit, Utrecht",
      "start_date": "sep 2017",
      "end_date": "heden",
      "description": "Als personal trainer help ik leden hun doel te bereiken...",
      "responsibilities": [
        "Instrueren en motiveren van leden",
        "Geven van personal training en groepslessen"
      ]
    }
  ],
  "skills": ["HITT", "Les Mills"],
  "traits": ["Proactieve houding", "Flexibel", "Doorzettingsvermogen"],
  "hobbies": ["Salsa dansen", "Vrijwilligerswerk met ouderen"]
}
```

## Optimization Workflow

DSPy can automatically optimize the extraction prompt using labeled examples. This is the main reason to use DSPy over plain OpenAI calls.

### 1. Add labeled examples

Create JSON files in `examples/` with this structure:

```json
{
  "resume_text": "Full text of the resume...",
  "entities": {
    "education": [...],
    "courses": [...],
    "work_experience": [...],
    "skills": [...],
    "traits": [...],
    "hobbies": [...]
  }
}
```

One example is included (`examples/martine_huizen.json`). Add more for better optimization.

### 2. Evaluate current performance

```bash
python evaluate.py
```

Prints per-example and aggregate scores (0.0-1.0).

### 3. Optimize

```bash
# BootstrapFewShot (default, fast, needs fewer examples)
python optimize.py

# MIPROv2 (heavier, potentially better with more examples)
python optimize.py --optimizer mipro
```

This saves `optimized_extractor.json`. The `extract.py` script automatically loads it on next run -- no code changes needed.

### 4. Iterate

Review extraction errors, add/fix labeled examples, re-run `python optimize.py`.

## Project Structure

| File | Purpose |
|---|---|
| `extract.py` | Main extraction pipeline and CLI entrypoint |
| `models.py` | Pydantic models for all entity types |
| `reader.py` | Document/image reading via GreenPT Documents API |
| `evaluate.py` | Metric functions and evaluation runner |
| `optimize.py` | DSPy prompt optimizer |
| `examples/` | Labeled training data (JSON files) |
| `optimized_extractor.json` | Auto-generated optimized prompt (after running optimize.py) |
| `requirements.txt` | Python dependencies |
| `.env` | Local configuration (not committed) |
| `.env.example` | Template for `.env` |
