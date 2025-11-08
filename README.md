# Drug Discovery Pipeline

Reproducible build script for extraction of PubMed abstracts and dialogue summaries.

## Features

- **PubMed Abstracts**: Fetch PubMed abstracts, extract drug candidates using LLM, and aggregate results
- **Dialogue Summaries**: Extract structured visit summaries from doctor-patient dialogues

## Setup

### Option 1: Using Conda (Recommended)

If you have conda installed, you can use the conda environment:

```bash
# Create and activate conda environment
conda create -n drug-discovery python=3.10
conda activate drug-discovery

# Install dependencies via conda/pip
conda install pandas biopython tqdm pydantic
pip install python-dotenv semlib openai
```

### Option 2: Using pip

Alternatively, install dependencies using pip:

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file in the project root with your OpenAI API key:

```env
OPENAI_API_KEY=your_api_key_here
EMAIL=your_email@example.com  # Optional, for NCBI etiquette
```

## Usage

### PubMed Pipeline

```bash
# Full pipeline: fetch abstracts, extract candidates, aggregate
python run.py pubmed

# Extract candidates from existing CSV
python run.py pubmed-fromcsv

# Smoke test with small in-memory data
python run.py pubmed-smoke
```

### Dialogue Pipeline

```bash
# Extract visit summaries from MTS-Dialog dataset
python run.py dialogue

# Smoke test with small in-memory dialogues
python run.py dialogue-smoke
```

### Combined

```bash
# Run both pipelines
python run.py all

# Clean output files
python run.py clean
```

## Output Files

- `data/alz_pubmed_medline_abstracts.csv` - Fetched PubMed abstracts
- `data/alz_pubmed_with_candidates.csv` - Abstracts with extracted drug candidates
- `data/visit_summaries.csv` - Structured dialogue summaries
- `semlib_cache.db` - LLM response cache (auto-generated)


