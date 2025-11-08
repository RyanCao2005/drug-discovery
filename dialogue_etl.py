#!/usr/bin/env python
"""
doctor_dialogues_etl.py

Refactor of notebook cells into clean, reusable functions:
- Load MTS-Dialog CSV (dialogue column) from public URL or local path
- Define VisitSummary schema (Pydantic)
- SemLib Session with OnDiskCache + batched map + backoff
- Extract structured fields per dialogue
- Save results CSV
- Compute Top-5 medications (normalized)

Usage examples:
  # Full run from URL, write outputs
  python doctor_dialogues_etl.py \
    --url "https://raw.githubusercontent.com/abachaa/MTS-Dialog/main/Main-Dataset/MTS-Dialog-TrainingSet.csv" \
    --out visit_summaries.csv

  # Run from local CSV
  python doctor_dialogues_etl.py --in-csv MTS-Dialog-TrainingSet.csv --out visit_summaries.csv
"""

import os
import math
import argparse
import asyncio
import re
from collections import Counter

import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from semlib import Session, OnDiskCache

DEFAULT_URL = "https://raw.githubusercontent.com/abachaa/MTS-Dialog/main/Main-Dataset/MTS-Dialog-TrainingSet.csv"
DEFAULT_OUT = "visit_summaries.csv"

def load_env():
    """
    Load environment variables from .env file.
    
    Sets up OpenAI API key from environment variables.
    """
    load_dotenv()
    os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY", "")


def build_session(model="openai/gpt-4.1-nano", max_concurrency=12, cache_path="semlib_cache.db"):
    """
    Create and configure a SemLib Session with on-disk caching.
    
    Args:
        model (str): LLM model identifier (default: "openai/gpt-4.1-nano").
        max_concurrency (int): Maximum number of concurrent LLM requests (default: 12).
        cache_path (str): Path to on-disk cache database file (default: "semlib_cache.db").
    
    Returns:
        Session: Configured SemLib Session instance with OnDiskCache.
    """
    load_env()
    return Session(
        cache=OnDiskCache(cache_path),
        model=model,
        max_concurrency=max_concurrency,
    )


def load_dialogues(url=None, in_csv=None, text_col_guess=("dialogue", "dialog", "conversation", "utterance", "text")):
    """
    Load dialogue text from a CSV file (URL or local path).
    
    Automatically detects the dialogue text column by searching for common column names.
    Falls back to the first column if no match is found.
    
    Args:
        url (str, optional): URL to CSV file containing dialogues.
        in_csv (str, optional): Local path to CSV file containing dialogues.
        text_col_guess (tuple): Column name patterns to search for (default: common dialogue column names).
    
    Returns:
        tuple: (list[str], pd.DataFrame) - List of dialogue strings and the full DataFrame.
    
    Raises:
        ValueError: If neither url nor in_csv is provided.
    """
    if url:
        df = pd.read_csv(url)
    elif in_csv:
        df = pd.read_csv(in_csv)
    else:
        raise ValueError("Provide --url or --in-csv")

    # pick the dialogue text column
    text_col = None
    for c in df.columns:
        if any(k in c.lower() for k in text_col_guess):
            text_col = c
            break
    if text_col is None:
        text_col = df.columns[0]  # fallback

    dialogues = df[text_col].dropna().astype(str).tolist()
    print(f"[load] Loaded {len(dialogues)} dialogues from column '{text_col}'")
    return dialogues, df


class VisitSummary(BaseModel):
    """
    Pydantic model for structured visit summary extracted from doctor-patient dialogues.
    
    Fields:
        chief_complaint (str): Primary reason for the patient visit.
        family_illnesses (list[str]): List of family medical conditions mentioned.
        medications (list[str]): List of medications mentioned by doctor or patient.
        non_medical_topics (list[str]): List of casual/small-talk topics discussed.
        allergy_related (str | bool | None): Whether the visit is allergy-related.
    """
    chief_complaint: str = ""
    family_illnesses: list[str] = Field(default_factory=list)
    medications: list[str] = Field(default_factory=list)
    non_medical_topics: list[str] = Field(default_factory=list)
    allergy_related: str | bool | None = None

SCHEMA_TEXT = """
Return JSON with these fields:
- chief_complaint: extract short phrase for why the patient came in
- family_illnesses: extract list of family medical conditions mentioned
- medications: extract list of medications that's mentioned by either doctor or patient in dialogue
- non_medical_topics: extract list of small-talk or casual topics (weather, sports, work, etc.)
- allergy_related: yes or no if the visit is about allergies by looking at the chief complaint and scanning the dialogue for allergy related terms
"""

TEMPLATE = f"""
You are a careful medical scribe extracting structured information from a doctor–patient dialogue.
{SCHEMA_TEXT}

Dialogue:
{{dialogue}}
""".strip()


async def map_batched(dialogues, template, return_type,
                      session=None,
                      batch_size=250, base_sleep=0.5, max_retries=6, pause_between_batches=0.25):
    """
    Process dialogues in batches with exponential backoff for rate limiting.
    
    Maps dialogues through LLM with automatic retry on rate limit errors (429).
    Uses exponential backoff to handle API rate limits gracefully.
    
    Args:
        dialogues (list[str]): List of dialogue strings to process.
        template (str): Template string with {dialogue} placeholder for formatting.
        return_type: Pydantic model class for structured output (e.g., VisitSummary).
        session (Session, optional): SemLib Session instance. Creates new one if None.
        batch_size (int): Number of dialogues per batch (default: 250).
        base_sleep (float): Initial sleep time for backoff in seconds (default: 0.5).
        max_retries (int): Maximum retry attempts per batch (default: 6).
        pause_between_batches (float): Seconds to pause between batches (default: 0.25).
    
    Returns:
        list: List of structured results matching return_type schema.
    """
    if session is None:
        session = build_session()

    results = []
    total = len(dialogues)
    num_batches = math.ceil(total / batch_size)

    for b in range(num_batches):
        start = b * batch_size
        end = min(start + batch_size, total)
        batch = dialogues[start:end]

        for attempt in range(max_retries):
            try:
                out = await session.map(
                    batch,
                    template=lambda d: template.format(dialogue=d),
                    return_type=return_type,
                )
                results.extend(out)
                break
            except Exception as e:
                msg = str(e).lower()
                if "rate limit" in msg or "429" in msg:
                    sleep_s = base_sleep * (2 ** attempt)
                    print(f"[batch {b+1}/{num_batches}] 429; retrying in {sleep_s:.1f}s")
                    await asyncio.sleep(sleep_s)
                    continue
                else:
                    # unexpected error — re-raise to see it
                    raise
        else:
            # exhausted retries; keep alignment with empty schemas
            print(f"[batch {b+1}/{num_batches}] giving up; inserting empty rows")
            results.extend([VisitSummary() for _ in batch])

        await asyncio.sleep(pause_between_batches)

    return results


async def extract_visit_summaries(dialogues,
                                  model="openai/gpt-4.1-nano",
                                  max_concurrency=12,
                                  cache_path="semlib_cache.db",
                                  batch_size=250, base_sleep=0.5, max_retries=6):
    """
    Extract structured visit summaries from doctor-patient dialogues.
    
    Uses LLM to extract structured information (chief complaint, medications, etc.)
    from dialogue text. Returns results as a DataFrame with VisitSummary fields.
    
    Args:
        dialogues (list[str]): List of dialogue strings to process.
        model (str): LLM model identifier (default: "openai/gpt-4.1-nano").
        max_concurrency (int): Maximum concurrent LLM requests (default: 12).
        cache_path (str): Path to on-disk cache database (default: "semlib_cache.db").
        batch_size (int): Number of dialogues per batch (default: 250).
        base_sleep (float): Initial backoff sleep time in seconds (default: 0.5).
        max_retries (int): Maximum retry attempts per batch (default: 6).
    
    Returns:
        pd.DataFrame: DataFrame with columns: chief_complaint, family_illnesses,
            medications, non_medical_topics, allergy_related.
    """
    session = build_session(model=model, max_concurrency=max_concurrency, cache_path=cache_path)

    results = await map_batched(
        dialogues,
        template=TEMPLATE,
        return_type=VisitSummary,
        session=session,
        batch_size=batch_size,
        base_sleep=base_sleep,
        max_retries=max_retries,
    )

    df = pd.DataFrame([r.model_dump() for r in results])
    # show cost if available
    try:
        print(f"[cost] estimated: ${session.total_cost():.4f}")
    except Exception:
        pass
    return df


def save_visit_summaries(df_structured, out_path=DEFAULT_OUT):
    """
    Save structured visit summaries DataFrame to CSV.
    
    Args:
        df_structured (pd.DataFrame): DataFrame with visit summary fields.
        out_path (str): Output file path (default: DEFAULT_OUT).
    
    Returns:
        str: The path where the file was saved.
    """
    df_structured.to_csv(out_path, index=False)
    print(f"[save] wrote → {out_path}")
    return out_path


def normalize_med(s):
    """
    Normalize a medication name by removing units and special characters.
    
    Converts to lowercase, removes dosage units (mg, mcg, tablets, etc.),
    removes special characters, and normalizes whitespace.
    
    Args:
        s (str): Raw medication name string.
    
    Returns:
        str: Normalized medication name, or empty string if input is not a string.
    """
    if not isinstance(s, str):
        return ""
    x = s.lower().strip()
    x = re.sub(r"[^a-z0-9\s\-\+]", "", x)
    x = re.sub(r"\b(mg|mcg|g|ml|tablet[s]?|tab[s]?|capsule[s]?|dose[s]?)\b", "", x)
    x = re.sub(r"\s+", " ", x).strip()
    return x


def top5_medications(df_structured):
    """
    Extract and rank the top 5 most frequently mentioned medications.
    
    Normalizes medication names and counts occurrences across all visit summaries.
    
    Args:
        df_structured (pd.DataFrame): DataFrame with 'medications' column containing lists.
    
    Returns:
        list[tuple]: List of (medication_name, count) tuples for top 5 medications,
            or empty list if 'medications' column is missing.
    """
    flat = []
    meds_col = df_structured.get("medications")
    if meds_col is None:
        print("[warn] 'medications' column not present")
        return []

    for meds in meds_col:
        if isinstance(meds, list):
            flat.extend(m for m in (normalize_med(m) for m in meds) if m)

    top5 = Counter(flat).most_common(5)
    print("Top 5 most-commonly mentioned medications:", top5)
    return top5


async def run(url=None, in_csv=None, out=DEFAULT_OUT,
              model="openai/gpt-4.1-nano", max_concurrency=12,
              cache_path="semlib_cache.db",
              batch_size=250, base_sleep=0.5, max_retries=6,
              show_top5=True):
    """
    Execute the complete dialogue processing pipeline.
    
    Orchestrates the full workflow: load dialogues from URL or CSV, extract
    structured visit summaries using LLM, save results, and optionally display
    top 5 medications.
    
    Args:
        url (str, optional): URL to CSV file containing dialogues.
        in_csv (str, optional): Local path to CSV file containing dialogues.
        out (str): Output CSV file path (default: DEFAULT_OUT).
        model (str): LLM model identifier (default: "openai/gpt-4.1-nano").
        max_concurrency (int): Maximum concurrent LLM requests (default: 12).
        cache_path (str): Path to on-disk cache database (default: "semlib_cache.db").
        batch_size (int): Number of dialogues per batch (default: 250).
        base_sleep (float): Initial backoff sleep time in seconds (default: 0.5).
        max_retries (int): Maximum retry attempts per batch (default: 6).
        show_top5 (bool): If True, print top 5 medications (default: True).
    """
    dialogues, _ = load_dialogues(url=url, in_csv=in_csv)
    structured = await extract_visit_summaries(
        dialogues,
        model=model,
        max_concurrency=max_concurrency,
        cache_path=cache_path,
        batch_size=batch_size,
        base_sleep=base_sleep,
        max_retries=max_retries,
    )
    save_visit_summaries(structured, out_path=out)
    if show_top5:
        top5_medications(structured)


def main():
    """
    Command-line entry point for dialogue ETL pipeline.
    
    Parses command-line arguments and executes the pipeline to extract structured
    visit summaries from doctor-patient dialogues. Supports loading from URL or
    local CSV file.
    """
    p = argparse.ArgumentParser(description="Extract structured insights from doctor–patient dialogues with SemLib.")
    g = p.add_mutually_exclusive_group(required=True)
    # DISCLAIMER THERE IS A RATE LIMIT ON THE training set downloads
    g.add_argument("--url", help="Public CSV URL (default: MTS-Dialog training set)")
    g.add_argument("--in-csv", help="Local CSV file path")
    p.add_argument("--out", default=DEFAULT_OUT, help="Output CSV path")
    p.add_argument("--model", default="openai/gpt-4.1-nano", help="LLM model (SemLib)")
    p.add_argument("--max-concurrency", type=int, default=12, help="Parallel LLM calls")
    p.add_argument("--cache-path", default="semlib_cache.db", help="On-disk cache file")
    p.add_argument("--batch-size", type=int, default=250, help="Batch size per map() call")
    p.add_argument("--base-sleep", type=float, default=0.5, help="Initial backoff seconds (rate limit handling)")
    p.add_argument("--max-retries", type=int, default=6, help="Max retries per batch on 429s")
    p.add_argument("--no-top5", action="store_true", help="Do not print Top-5 medications")
    args = p.parse_args()

    # default URL if provided flag present without value
    url = args.url if args.url else None
    if args.url is None and args.in_csv is None:
        url = DEFAULT_URL

    asyncio.run(run(
        url=url,
        in_csv=args.in_csv,
        out=args.out,
        model=args.model,
        max_concurrency=args.max_concurrency,
        cache_path=args.cache_path,
        batch_size=args.batch_size,
        base_sleep=args.base_sleep,
        max_retries=args.max_retries,
        show_top5=(not args.no_top5),
    ))

if __name__ == "__main__":
    main()
