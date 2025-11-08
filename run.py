#!/usr/bin/env python
"""
run.py — Reproducible build script for extraction of pubmed abstracts and dialogue summaries.

Targets:
  pubmed           -> Fetch PubMed abstracts + extract candidates + aggregate (small default retmax)
  pubmed-fromcsv   -> Load existing abstracts CSV, extract candidates, aggregate
  pubmed-smoke     -> Tiny in-memory abstracts -> LLM extraction (no PubMed fetch)
  dialogue         -> Load MTS-Dialog CSV (URL or local) -> extract structured visit summaries
  dialogue-smoke   -> Tiny in-memory dialogues -> extraction (no CSV download)
  all              -> pubmed + dialogue
  clean            -> remove common output CSVs

Usage examples:
  python run.py pubmed
  python run.py dialogue
  python run.py all
  python run.py clean
"""

import os
import sys
import asyncio
import pandas as pd

import pubMed_abstracts_etl as pub

try:
    import dialogue_etl as dlg
except ImportError:
    try:
        import doctor_dialogues_etl as dlg
    except ImportError:
        dlg = None

# --------- Defaults / Paths ----------
QUERY = '(Alzheimer Disease[MeSH Terms]) AND ("drug repurposing" OR "drug repositioning")'
RETMAX = 30  # small/fast sanity run

OUT_ABS = "data/alz_pubmed_medline_abstracts.csv"
OUT_CAND = "data/alz_pubmed_with_candidates.csv"

DIALOGUE_URL = "https://raw.githubusercontent.com/abachaa/MTS-Dialog/main/Main-Dataset/MTS-Dialog-TrainingSet.csv"
OUT_VISITS = "data/visit_summaries.csv"


def _ensure_dir(path):
    """
    Ensure the parent directory of the given path exists.
    
    Args:
        path (str): File path whose parent directory should be created.
    """
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

async def target_pubmed():
    """Live end-to-end: PubMed fetch -> candidates -> aggregate."""
    _ensure_dir(OUT_ABS)
    _ensure_dir(OUT_CAND)
    await pub.run_pipeline(
        query=QUERY,
        retmax=RETMAX,
        out_abstracts=OUT_ABS,
        out_candidates=OUT_CAND,  
        extract_only=False,
        aggregate=True,
    )
    try:
        df = pd.read_csv(OUT_CAND)
        print("\n[pubmed] sample rows:")
        print(df[["PMID", "Title", "Candidates"]].head(5).to_string(index=False))
    except Exception as e:
        print("[pubmed] could not read output CSV:", e)


async def target_pubmed_fromcsv(path=OUT_ABS):
    """If you already have abstracts CSV, only run extraction."""
    if not os.path.exists(path):
        print(f"[pubmed-fromcsv] not found: {path}")
        return
    _ensure_dir(OUT_CAND)
    await pub.run_pipeline(
        in_abstracts=path,
        out_candidates=OUT_CAND,
        extract_only=True,
        aggregate=True,
    )
    try:
        df = pd.read_csv(OUT_CAND)
        print("\n[pubmed-fromcsv] sample rows:")
        print(df[["PMID", "Title", "Candidates"]].head(5).to_string(index=False))
    except Exception as e:
        print("[pubmed-fromcsv] could not read output CSV:", e)


async def target_pubmed_smoke():
    """No PubMed calls — small in-memory abstracts to test LLM + aggregation."""
    rows = [
        {"PMID": "S1", "Title": "Insulin signaling in AD",
         "Abstract": "We discuss insulin and metformin as potential modulators of Alzheimer's pathology."},
        {"PMID": "S2", "Title": "Cholinergic therapies",
         "Abstract": "Donepezil and memantine are evaluated for symptom management in Alzheimer’s disease."},
        {"PMID": "S3", "Title": "PPAR-gamma agonists",
         "Abstract": "Pioglitazone shows promise in reducing amyloid deposition in preclinical models."},
    ]
    df = pd.DataFrame(rows)
    df_with = await pub.extract_candidates(df)
    _ensure_dir(OUT_CAND)
    pub.save_csv(df_with, OUT_CAND)
    top = pub.aggregate_top_drugs(df_with, top_k=10)
    print("\n[pubmed-smoke] top candidates:")
    if len(top) == 0:
        print("(none)")
    else:
        print("\n".join(f"{name}: {count}" for name, count in top))

    print("\n[pubmed-smoke] sample rows:")
    print(df_with[["PMID", "Title", "Candidates"]].to_string(index=False))

async def target_dialogue():
    """Live run: load MTS-Dialog CSV -> extract visit summaries."""
    if dlg is None:
        print("[dialogue] No dialogue ETL module found (dialogue_etl.py or doctor_dialogues_etl.py).")
        return

    _ensure_dir(OUT_VISITS)

    if hasattr(dlg, "run"):
        await dlg.run(url=DIALOGUE_URL, out=OUT_VISITS)
    elif hasattr(dlg, "run_etl"):
        await dlg.run_etl(url=DIALOGUE_URL, out_csv=OUT_VISITS)
    else:
        print("[dialogue] Could not find a runnable entrypoint (run or run_etl).")
        return

    try:
        df = pd.read_csv(OUT_VISITS)
        print("\n[dialogue] sample rows:")
        keep = [c for c in df.columns if c in
                ["chief_complaint", "family_illnesses", "medications", "non_medical_topics", "allergy_related"]]
        print(df[keep].head(5).to_string(index=False))
    except Exception as e:
        print("[dialogue] could not read output CSV:", e)


async def target_dialogue_smoke():
    """No CSV download — tiny in-memory convos to test extraction."""
    if dlg is None:
        print("[dialogue-smoke] No dialogue ETL module found.")
        return

    convos = [
        "Doctor: What brings you in? Patient: I've had dizziness and nausea for two days.",
        "Doctor: Any family history? Patient: My mother has diabetes and my grandfather had hypertension.",
        "Patient: A lingering cough from last week, nothing else.",
    ]

    if hasattr(dlg, "extract_visit_summaries"):
        df_struct = await dlg.extract_visit_summaries(convos)
        print("\n[dialogue-smoke] sample extracted rows:")
        print(df_struct.head(3).to_string(index=False))
    else:
        print("[dialogue-smoke] Low-level extractor not found; running full dialogue target instead.")
        await target_dialogue()


# =========================
# Orchestration
# =========================

def target_clean():
    """
    Remove common output CSV files and test files.
    
    Deletes output files from previous runs including abstracts, candidates,
    visit summaries, and test files. Silently continues if files don't exist.
    """
    for p in [
        OUT_ABS, OUT_CAND, OUT_VISITS,
        "data/alz_pubmed_medline_abstracts.test.csv",
        "data/alz_pubmed_with_candidates.test.csv",
        "visit_summaries.test.csv",
        "visit_summaries.smoke.csv",
    ]:
        if os.path.exists(p):
            try:
                os.remove(p)
                print(f"[clean] removed {p}")
            except Exception:
                pass


async def main(targets):
    """
    Main entry point for the pipeline orchestrator.
    
    Args:
        targets (list[str]): List of target names to execute. Valid targets:
            - "pubmed": Fetch and process PubMed abstracts
            - "pubmed-fromcsv": Process existing abstracts CSV
            - "pubmed-smoke": Run smoke test with in-memory data
            - "dialogue": Process dialogue dataset
            - "dialogue-smoke": Run dialogue smoke test
            - "all": Run both pubmed and dialogue pipelines
            - "clean": Remove output files
    """
    if not targets:
        print(__doc__)
        return

    # Helpful warning if OPENAI key missing for LLM targets
    needs_key = any(t in targets for t in ["pubmed", "pubmed-fromcsv", "pubmed-smoke", "dialogue", "dialogue-smoke", "all"])
    if needs_key and not os.getenv("OPENAI_API_KEY"):
        print("[WARN] OPENAI_API_KEY is not set; put it in .env or export it. LLM calls will fail.")

    for t in targets:
        if t == "pubmed":
            await target_pubmed()
        elif t == "pubmed-fromcsv":
            await target_pubmed_fromcsv()
        elif t == "pubmed-smoke":
            await target_pubmed_smoke()
        elif t == "dialogue":
            await target_dialogue()
        elif t == "dialogue-smoke":
            await target_dialogue_smoke()
        elif t == "all":
            await target_pubmed()
            await target_dialogue()
        elif t == "clean":
            target_clean()
        else:
            print(f"[skip] unknown target: {t}")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
