import os
import time
import argparse
import asyncio
import csv
import re
from collections import Counter
from io import StringIO

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm
from Bio import Entrez, Medline
from semlib import Session


def load_env():
    """
    Load environment variables from .env file.
    
    Sets up NCBI Entrez email (optional) and OpenAI API key from environment.
    """
    load_dotenv()
    Entrez.email = os.getenv("EMAIL", "")  # optional for NCBI etiquette
    os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY", "")


def build_session(model="openai/gpt-4.1-mini", max_concurrency=5):
    """
    Create and configure a SemLib Session for LLM operations.
    
    Args:
        model (str): LLM model identifier (default: "openai/gpt-4.1-mini").
        max_concurrency (int): Maximum number of concurrent LLM requests (default: 5).
    
    Returns:
        Session: Configured SemLib Session instance.
    """
    load_env()
    return Session(model=model, max_concurrency=max_concurrency)


def search_pmids(query, retmax):
    """
    Search PubMed database for article IDs (PMIDs) matching a query.
    
    Args:
        query (str): PubMed search query (e.g., MeSH terms, keywords).
        retmax (int): Maximum number of PMIDs to return.
    
    Returns:
        list[str]: List of PubMed IDs matching the query.
    """
    load_env()
    handle = Entrez.esearch(db="pubmed", term=query, retmax=retmax)
    record = Entrez.read(handle)
    handle.close()
    pmids = record["IdList"]
    print(f"Found {len(pmids)} PubMed records")
    return pmids


def fetch_medline_abstracts(pmids, batch_size=20, sleep=0.4):
    """
    Fetch MEDLINE records from PubMed and parse into a DataFrame.
    
    Retrieves abstracts in batches to respect NCBI rate limits. Extracts
    PMID, Title, Abstract, Authors, Journal, and Year fields.
    
    Args:
        pmids (list[str]): List of PubMed IDs to fetch.
        batch_size (int): Number of records to fetch per batch (default: 20).
        sleep (float): Seconds to sleep between batches (default: 0.4).
    
    Returns:
        pd.DataFrame: DataFrame with columns: PMID, Title, Abstract, Authors, Journal, Year.
    """
    load_env()
    abstracts = []
    for start in tqdm(range(0, len(pmids), batch_size)):
        end = min(start + batch_size, len(pmids))
        id_chunk = pmids[start:end]
        handle = Entrez.efetch(
            db="pubmed",
            id=",".join(id_chunk),
            rettype="medline",
            retmode="text"
        )
        records = Medline.parse(handle)
        for r in records:
            abstracts.append({
                "PMID": r.get("PMID", ""),
                "Title": r.get("TI", ""),
                "Abstract": r.get("AB", ""),
                "Authors": ", ".join(r.get("AU", [])),
                "Journal": r.get("JT", ""),
                "Year": r.get("DP", "").split(" ")[0],
            })
        handle.close()
        time.sleep(sleep)  # respect NCBI rate limits
    df = pd.DataFrame(abstracts)
    print(f"Retrieved {len(df)} abstracts")
    return df


def save_csv(df, path):
    """
    Save a DataFrame to a CSV file.
    
    Args:
        df (pd.DataFrame): DataFrame to save.
        path (str): Output file path.
    
    Returns:
        str: The path where the file was saved.
    """
    df.to_csv(path, index=False)
    print(f"Saved → {path}")
    return path


async def extract_candidates(df, model="openai/gpt-4.1-mini", max_concurrency=5):
    """
    Extract drug candidates from PubMed abstracts using LLM.
    
    Uses SemLib to map over abstracts and extract drug names that could be
    repurposed for Alzheimer's disease. Adds a 'Candidates' column to the DataFrame.
    
    Args:
        df (pd.DataFrame): DataFrame containing 'Abstract' column.
        model (str): LLM model identifier (default: "openai/gpt-4.1-mini").
        max_concurrency (int): Maximum concurrent LLM requests (default: 5).
    
    Returns:
        pd.DataFrame: Original DataFrame with added 'Candidates' column containing
            comma-separated drug names.
    """
    session = build_session(model=model, max_concurrency=max_concurrency)
    texts = df["Abstract"].fillna("").tolist()

    drug_candidates = await session.map(
        texts,
        template=(
            "From this abstract, extract any candidate drugs or compounds mentioned "
            "that could be repurposed for Alzheimer's disease. "
            "Reply with a comma-separated list of names. {}"
        ),
    )

    df = df.copy()
    df["Candidates"] = drug_candidates
    return df


# aggregation function for top drugs

def _clean_token(drug):
    """
    Clean and normalize a drug name token.
    
    Removes special characters, trims whitespace, and converts to title case.
    
    Args:
        drug (str): Raw drug name string.
    
    Returns:
        str: Cleaned and normalized drug name.
    """
    drug = re.sub(r"[^a-zA-Z0-9\s-]", "", str(drug))
    return drug.strip().title()


def aggregate_top_drugs(df, top_k=20):
    """
    Aggregate and rank the most frequently mentioned drug candidates.
    
    Parses comma-separated candidate lists, cleans drug names, and counts
    occurrences to identify the top candidates across all abstracts.
    
    Args:
        df (pd.DataFrame): DataFrame with 'Candidates' column.
        top_k (int): Number of top drugs to return (default: 20).
    
    Returns:
        pd.DataFrame: DataFrame with columns 'Drug' and 'Mentions', sorted by
            mention count in descending order.
    """
    all_drugs = []
    for cand_str in df["Candidates"].dropna():
        for d in str(cand_str).split(","):
            d = _clean_token(d)
            if len(d) > 2:
                all_drugs.append(d)

    counts = Counter(all_drugs)
    top = pd.DataFrame(counts.most_common(top_k), columns=["Drug", "Mentions"])
    return top


async def run_pipeline(query=None, retmax=500,
                      in_abstracts=None,
                      out_abstracts="alz_pubmed_medline_abstracts.csv",
                      out_candidates="alz_pubmed_with_candidates.csv",
                      model="openai/gpt-4.1-mini", max_concurrency=5,
                      extract_only=False, aggregate=True):
    """
    Execute the complete PubMed abstracts processing pipeline.
    
    Orchestrates the full workflow: fetch abstracts from PubMed (or load from CSV),
    extract drug candidates using LLM, save results, and optionally aggregate
    top drugs. Can run in extraction-only mode when abstracts CSV already exists.
    
    Args:
        query (str, optional): PubMed search query. Required if in_abstracts is None.
        retmax (int): Maximum number of abstracts to fetch (default: 500).
        in_abstracts (str, optional): Path to existing abstracts CSV file.
        out_abstracts (str): Output path for fetched abstracts CSV (default: "alz_pubmed_medline_abstracts.csv").
        out_candidates (str): Output path for candidates CSV (default: "alz_pubmed_with_candidates.csv").
        model (str): LLM model identifier (default: "openai/gpt-4.1-mini").
        max_concurrency (int): Maximum concurrent LLM requests (default: 5).
        extract_only (bool): If True, skip fetching and only run extraction (default: False).
        aggregate (bool): If True, compute and print top drugs (default: True).
    
    Raises:
        ValueError: If query is not provided when in_abstracts is None, or if
            input CSV doesn't contain 'Abstract' column in extract_only mode.
    """
    if in_abstracts:
        df = pd.read_csv(in_abstracts)
        print(f"Loaded {len(df)} abstracts from {in_abstracts}")
    else:
        if not query:
            raise ValueError("Provide --query or --in-abstracts")
        pmids = search_pmids(query, retmax)
        df = fetch_medline_abstracts(pmids)
        save_csv(df, out_abstracts)

    if extract_only and "Abstract" not in df.columns:
        raise ValueError("Input CSV must contain an 'Abstract' column for extraction.")

    df_with_cands = await extract_candidates(df, model=model, max_concurrency=max_concurrency)
    save_csv(df_with_cands, out_candidates)

    if aggregate:
        top = aggregate_top_drugs(df_with_cands, top_k=20)
        print("\nTop 20 candidate drugs:")
        if len(top) == 0:
            print("(none)")
        else:
            for _, row in top.iterrows():
                print(f"{row['Drug']}: {row['Mentions']}")


def main():
    """
    Command-line entry point for PubMed abstracts ETL pipeline.
    
    Parses command-line arguments and executes the pipeline with specified
    parameters. Supports fetching from PubMed or processing existing CSV files.
    """
    p = argparse.ArgumentParser(description="PubMed Abstracts → Candidates ETL (refactored notebook cells)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--query", help="Entrez search query (e.g., (Alzheimer Disease[MeSH Terms]) AND (\"drug repurposing\" OR \"drug repositioning\"))")
    g.add_argument("--in-abstracts", help="Existing CSV with columns incl. 'Abstract'")

    p.add_argument("--retmax", type=int, default=500, help="Max records to fetch with --query")
    p.add_argument("--out-abstracts", default="alz_pubmed_medline_abstracts.csv", help="Where to save fetched abstracts CSV")
    p.add_argument("--out-candidates", default="alz_pubmed_with_candidates.csv", help="Where to save CSV with 'Candidates'")
    p.add_argument("--model", default="openai/gpt-4.1-mini", help="SemLib/OpenAI model")
    p.add_argument("--max-concurrency", type=int, default=5)
    p.add_argument("--extract-only", action="store_true", help="Skip fetch/save abstracts; only run LLM extraction")
    p.add_argument("--no-aggregate", action="store_true", help="Skip printing top-20 drugs")
    args = p.parse_args()

    asyncio.run(run_pipeline(
        query=args.query,
        retmax=args.retmax,
        in_abstracts=args.in_abstracts,
        out_abstracts=args.out_abstracts,
        out_candidates=args.out_candidates,
        model=args.model,
        max_concurrency=args.max_concurrency,
        extract_only=args.extract_only,
        aggregate=(not args.no_aggregate),
    ))


if __name__ == "__main__":
    main()
