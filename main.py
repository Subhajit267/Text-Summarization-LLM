"""
------------------------------------------------------------
Project           : Text Summarization using LLM
Authors           : Subhajit Halder (Roll No: 24101106045)
                    Tanmoy Santra   (Roll No: 24101106011)
Date Created      : 2026-09-13
Date Last Modified: 2026-09-24
Module            : ROOT
File              : main.py
About             : Entry point. Loads a CNN/DailyMail subset, runs the
                    extractive (TextRank), LLM (DistilBART), and RAG
                    (FLAN-T5 + retrieved exemplars) summarizers over it,
                    scores all three against the dataset's reference
                    summaries, and writes the per-article detail plus the
                    aggregate comparison table to results/.
Revisions:
- 2026-09-13  Initial implementation.
- 2026-09-24  Added RAG-based summarization as a third comparison method.
------------------------------------------------------------
Disclaimer: This project has been developed solely to fulfil the
submission requirements of the AI Assignment under the guidance of
Prof. Somenath Dhibar, Dept. of IT, Jalpaiguri Government Engineering
College (JGEC), 2026.
------------------------------------------------------------
"""

import pandas as pd

from data.loader import load_articles
from eval.metrics import build_comparison_table
from extractive.textrank_summarizer import summarize_dataset as run_extractive
from llm.llm_summarizer import summarize_dataset as run_llm
from rag.rag_summarizer import summarize_dataset as run_rag

'''
Kept small on purpose: DistilBART runs on CPU in this environment, and
even 25 articles takes a couple of minutes end-to-end. Raise this once
the pipeline is confirmed working and there's time/compute to spare for a
larger evaluation run.
'''
NUM_SAMPLES = 25
RESULTS_DIR = "results"


def main() -> None:
    print(f"Loading {NUM_SAMPLES} articles from CNN/DailyMail (test split)...")
    rows = load_articles(num_samples=NUM_SAMPLES)

    print("Running extractive (TextRank) summarization...")
    rows = run_extractive(rows)

    print("Running LLM (DistilBART) summarization...")
    rows = run_llm(rows)

    print("Running RAG (FLAN-T5 + retrieved exemplars) summarization...")
    rows = run_rag(rows)

    print("Scoring against reference summaries (ROUGE + BERTScore)...")
    comparison = build_comparison_table(
        rows,
        summary_keys={
            "extractive": "extractive_summary",
            "llm": "llm_summary",
            "rag": "rag_summary",
        },
    )

    detail_path = f"{RESULTS_DIR}/per_article_summaries.csv"
    comparison_path = f"{RESULTS_DIR}/method_comparison.csv"

    pd.DataFrame(rows).to_csv(detail_path, index=False)
    comparison.to_csv(comparison_path, index=False)

    print("\n=== Method comparison (higher is better for all columns) ===")
    print(comparison.to_string(index=False))
    print(f"\nSaved per-article detail to {detail_path}")
    print(f"Saved comparison table to {comparison_path}")


if __name__ == "__main__":
    main()
