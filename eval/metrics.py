"""
------------------------------------------------------------
Project           : Text Summarization using LLM
Authors           : Subhajit Halder (Roll No: 24101106045)
                    Tanmoy Santra   (Roll No: 24101106011)
Date Created      : 2026-09-13
Date Last Modified: 2026-09-13
Module            : EVAL
File              : metrics.py
About             : Scores extractive, LLM and RAG summaries against the
                    dataset's reference summaries using ROUGE-1/2/L
                    (lexical overlap) and BERTScore (semantic similarity),
                    then aggregates both into a single per-method
                    comparison table for the assignment writeup.
Revisions:
- 2026-09-13  Initial implementation.
------------------------------------------------------------
Disclaimer: This project has been developed solely to fulfil the
submission requirements of the AI Assignment under the guidance of
Prof. Somenath Dhibar, Dept. of IT, Jalpaiguri Government Engineering
College (JGEC), 2026.
------------------------------------------------------------
"""

import pandas as pd
from bert_score import score as bert_score
from rouge_score import rouge_scorer

_rouge = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)


# Computes per-sample ROUGE F1 scores for one (candidate, reference) pair.
def _rouge_f1(candidate: str, reference: str) -> dict:
    scores = _rouge.score(reference, candidate)
    return {key: value.fmeasure for key, value in scores.items()}


# BERTScore is computed in a single batched call across all candidates
# rather than per-sample -- it loads its own BERT model internally, so
# calling it in a loop would reload/rerun that model once per article
# instead of once per method.
def _bert_f1(candidates: list[str], references: list[str]) -> list[float]:
    _, _, f1 = bert_score(candidates, references, lang="en", verbose=False)
    return f1.tolist()


# Scores one method's summaries (`summary_key`, e.g. "extractive_summary")
# against the reference summaries in `rows`. Returns both the per-row
# scores (for inspecting individual articles) and the method's aggregate
# averages (for the comparison table).
def evaluate_method(rows: list[dict], summary_key: str) -> tuple[pd.DataFrame, dict]:
    candidates = [row[summary_key] for row in rows]
    references = [row["reference_summary"] for row in rows]

    rouge_rows = [_rouge_f1(c, r) for c, r in zip(candidates, references)]
    bert_f1 = _bert_f1(candidates, references)

    per_row = pd.DataFrame(rouge_rows)
    per_row["bertscore_f1"] = bert_f1
    per_row["id"] = [row["id"] for row in rows]

    averages = per_row.drop(columns="id").mean().to_dict()
    return per_row, averages


# Builds the final side-by-side table: one row per method, one column per
# metric. `summary_keys` maps a display name (e.g. "extractive") to the
# dict key holding that method's generated summary (e.g. "extractive_summary").
def build_comparison_table(rows: list[dict], summary_keys: dict[str, str]) -> pd.DataFrame:
    summary_rows = []
    for method_name, summary_key in summary_keys.items():
        _, averages = evaluate_method(rows, summary_key)
        summary_rows.append({"method": method_name, **averages})
    return pd.DataFrame(summary_rows)
