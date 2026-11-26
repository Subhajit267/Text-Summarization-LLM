<div align="center">

# Text Summarization using LLM

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow?logo=huggingface&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-CNN%2FDailyMail-lightgrey)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)
![Course](https://img.shields.io/badge/Course-AI%20Assignment-orange)

A comparative study of extractive and abstractive summarization — TextRank versus a fine-tuned transformer — evaluated head to head on the CNN/DailyMail news corpus using ROUGE and BERTScore.

</div>

---

## Table of Contents

- [Overview](#overview)
- [Project Information](#project-information)
- [Objective](#objective)
- [Methodology](#methodology)
- [Pipeline Flow](#pipeline-flow)
- [Architecture](#architecture)
- [System Modules](#system-modules)
- [File Structure](#file-structure)
- [Setup](#setup)
- [Usage](#usage)
- [Evaluation Metrics](#evaluation-metrics)
- [Results](#results)
- [Dataset](#dataset)
- [Models & Libraries](#models--libraries)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [Development Notes](#development-notes)
- [Authors & Acknowledgements](#authors--acknowledgements)
- [Disclaimer](#disclaimer)

---

## Overview

This project answers a simple question with a controlled experiment rather than an assumption — does an abstractive, LLM-based summarizer actually outperform a classical extractive one, and by how much, on a standard benchmark.

Two summarizers are run over an identical set of CNN/DailyMail articles and scored against the same human-written reference summaries, so every metric reported is a direct, like-for-like comparison rather than two numbers pulled from separate experiments:

- **Extractive** — TextRank, a graph-based ranking algorithm that selects and reorders existing sentences from the source article. No generation, no model training — the summary is entirely built from the article's own text.
- **Abstractive** — DistilBART, a distilled transformer fine-tuned specifically for news summarization, generating new sentences that paraphrase the article rather than copy it verbatim.

## Project Information

| Field | Detail |
|---|---|
| Project Title | Text Summarization using LLM |
| Course | AI Assignment |
| Guide | Prof. Somenath Dhibar |
| Department | Information Technology |
| Institution | Jalpaiguri Government Engineering College (JGEC) |
| Academic Year | 2026 |
| Date Created | 2026-09-13 |

### Authors

| Name | Roll Number |
|---|---|
| Subhajit Halder | 24101106045 |
| Tanmoy Santra | 24101106011 |

---

## Objective

To implement, run, and evaluate both an extractive and an abstractive text summarization method on a common dataset and report — with numbers, not intuition — which approach produces summaries closer to human-written references, and why that gap exists.

---

## Methodology

1. **Data Loading** — a fixed-size subset of CNN/DailyMail (Hermann et al., 2015) is pulled via Hugging Face `datasets`, using the non-anonymized `3.0.0` configuration — the version most summarization papers benchmark against, chosen specifically so these results stay comparable to published baselines rather than to an ad hoc variant.
2. **Extractive Summarization** — each article is parsed with `sumy`'s TextRank implementation and reduced to its three highest-ranked sentences, a length chosen to match the typical 3–4 sentence span of the dataset's own reference summaries.
3. **Abstractive Summarization** — each article is passed through `sshleifer/distilbart-cnn-12-6` via Hugging Face `transformers`, run fully locally with no external API dependency.
4. **Evaluation** — both summary sets are scored against the dataset's reference summaries using ROUGE-1/2/L and BERTScore, so lexical overlap and semantic similarity are both captured rather than just one.
5. **Reporting** — per-article outputs and an aggregate comparison table are written to `results/` as CSV, forming the basis of the numbers in this document.

## Pipeline Flow

```mermaid
flowchart TD
    A[Load N articles: CNN/DailyMail test split] --> B[Extractive summarizer: TextRank via sumy]
    A --> C[Abstractive summarizer: DistilBART via transformers]
    B --> D[Score vs reference: ROUGE-1/2/L]
    C --> D
    B --> E[Score vs reference: BERTScore F1]
    C --> E
    D --> F[Aggregate comparison table]
    E --> F
    F --> G[results/method_comparison.csv]
    B --> H[results/per_article_summaries.csv]
    C --> H
```

---

## Architecture

`main.py` is a thin orchestrator — it holds no summarization or scoring logic itself, only the sequence in which the other four modules run:

```mermaid
flowchart LR
    subgraph Entry Point
        M[main.py]
    end
    subgraph Data
        D[data/loader.py]
    end
    subgraph Summarizers
        E[extractive/textrank_summarizer.py]
        L[llm/llm_summarizer.py]
    end
    subgraph Evaluation
        V[eval/metrics.py]
    end
    M --> D
    D --> M
    M --> E
    M --> L
    E --> M
    L --> M
    M --> V
    V --> M
    M --> R[results/*.csv]
```

Each module depends only on plain Python dicts (the `{id, article, reference_summary}` row shape) to communicate — no module imports another's internals, which keeps the extractive and LLM paths independently testable and swappable.

---

## System Modules

| Module | Responsibility |
|---|---|
| `data/loader.py` | Loads and normalizes a fixed-size CNN/DailyMail subset into a uniform row shape |
| `extractive/textrank_summarizer.py` | TextRank-based extractive summarization via `sumy` |
| `llm/llm_summarizer.py` | Abstractive summarization via a locally-run DistilBART pipeline |
| `eval/metrics.py` | ROUGE-1/2/L and BERTScore evaluation, aggregated into a per-method comparison table |
| `main.py` | Orchestrates the full pipeline end to end and writes results to disk |

---

## File Structure

```
text-summarization-llm/
├── main.py                          Entry point — orchestrates the full pipeline
├── requirements.txt                 Python dependencies
├── data/
│   ├── __init__.py
│   └── loader.py                    CNN/DailyMail dataset loading
├── extractive/
│   ├── __init__.py
│   └── textrank_summarizer.py       TextRank-based extractive summarizer
├── llm/
│   ├── __init__.py
│   └── llm_summarizer.py            DistilBART-based abstractive summarizer
├── eval/
│   ├── __init__.py
│   └── metrics.py                   ROUGE + BERTScore evaluation
└── results/
    ├── per_article_summaries.csv    Per-article generated summaries
    └── method_comparison.csv        Aggregate metric comparison
```

---

## Setup

Prerequisites — Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Usage

```bash
python main.py
```

This loads the configured number of articles, runs both summarizers, scores the outputs, prints the comparison table to the console, and writes both CSV files to `results/`.

The sample size is controlled by `NUM_SAMPLES` in `main.py` — kept small by default since DistilBART runs on CPU in the reference environment, where even 25 articles takes a couple of minutes end to end.

---

## Evaluation Metrics

| Metric | What it measures |
|---|---|
| ROUGE-1 | Unigram overlap between generated and reference summary |
| ROUGE-2 | Bigram overlap — sensitive to phrase-level similarity, not just word choice |
| ROUGE-L | Longest common subsequence — rewards matching sentence structure and order |
| BERTScore (F1) | Contextual embedding similarity — captures paraphrases that ROUGE's exact n-gram matching misses |

ROUGE and BERTScore are reported together deliberately — ROUGE alone would penalize an abstractive model for correctly paraphrasing instead of copying, while BERTScore alone would miss cases where an extractive method matches the reference's exact wording almost verbatim.

---

## Results

Evaluation over 25 articles from the CNN/DailyMail test split:

| Method | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore (F1) |
|---|---|---|---|---|
| Extractive (TextRank) | 0.228 | 0.060 | 0.152 | 0.849 |
| Abstractive (DistilBART) | 0.358 | 0.146 | 0.268 | 0.880 |

The abstractive method outperforms the extractive baseline on every metric — most notably on ROUGE-2, where its score is more than double the extractive method's. This is consistent with the wider literature: fine-tuned abstractive models tend to better match a reference summary's phrasing, since they generate text rather than being limited to the sentences the source article happened to contain.

---

## Dataset

| Field | Detail |
|---|---|
| Name | CNN/DailyMail |
| Version | 3.0.0 (non-anonymized) |
| Source | [`abisee/cnn_dailymail`](https://huggingface.co/datasets/abisee/cnn_dailymail) on the Hugging Face Hub |
| Reference | Hermann et al., *Teaching Machines to Read and Comprehend*, 2015 |
| Split used | `test` |
| Samples evaluated | 25 |

---

## Models & Libraries

| Component | Tool / Model |
|---|---|
| Extractive summarizer | `sumy` (TextRank) |
| Abstractive summarizer | `sshleifer/distilbart-cnn-12-6` via `transformers` |
| Lexical evaluation | `rouge-score` |
| Semantic evaluation | `bert-score` |
| Data handling | `pandas`, `datasets` |

---

## Limitations

- Evaluation is limited to 25 articles due to CPU-only inference constraints in the reference environment — a larger run would tighten the confidence in these numbers.
- DistilBART is used purely for inference — no fine-tuning is performed on this dataset specifically.
- The extractive summary length is fixed at three sentences rather than scaled to article length.
- Results reflect a single run; no variance across repeated runs is reported, though both methods are deterministic given fixed inputs.

---

## Future Work

- Scale `NUM_SAMPLES` up once more compute or GPU access is available, to report metrics with tighter statistical confidence.
- Compare additional abstractive models (e.g. `facebook/bart-large-cnn`, `google/pegasus-cnn_dailymail`) against the same baseline.
- Add qualitative error analysis — categorizing failure cases (hallucination, truncation, redundancy) rather than only aggregate scores.

---

## Development Notes

This project was implemented as a single, complete pass rather than in incremental released versions — there is one dataset loader, one extractive summarizer, one abstractive summarizer, and one evaluation module, each written once and verified together via an end-to-end run whose output is checked into `results/`.

| Date | Description |
|---|---|
| 2026-09-13 | Initial implementation — data loader, TextRank extractive summarizer, DistilBART abstractive summarizer, ROUGE/BERTScore evaluation, and a verified end-to-end run over 25 articles. |

---

## Authors & Acknowledgements

**Subhajit Halder** — Roll No. 24101106045
**Tanmoy Santra** — Roll No. 24101106011

Developed under the guidance of **Prof. Somenath Dhibar**, Department of Information Technology, Jalpaiguri Government Engineering College (JGEC).

---

## Disclaimer

This project has been developed solely to fulfil the submission requirements of the AI Assignment under the guidance of Prof. Somenath Dhibar, Department of Information Technology, Jalpaiguri Government Engineering College (JGEC), 2026.

