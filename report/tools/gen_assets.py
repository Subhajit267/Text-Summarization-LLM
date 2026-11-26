"""Builds report/generated/*.tex from the real outputs in code/results/ and the run log.

Run from the report/ folder with the project venv:
    ..\\code\\.venv\\Scripts\\python.exe tools\\gen_assets.py
Every number in the LaTeX report comes from here -- nothing is typed by hand.
"""
import os
import re
import sys
import unicodedata

import pandas as pd
from rouge_score import rouge_scorer

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.dirname(HERE)
CODE = os.path.join(os.path.dirname(REPORT), "code")
OUT = os.path.join(REPORT, "generated")
os.makedirs(OUT, exist_ok=True)

METHODS = [("extractive", "extractive_summary", "Ext"),
           ("rag", "rag_summary", "Rag"),
           ("llm", "llm_summary", "Llm")]
METRICS = [("rouge1", "RougeOne"), ("rouge2", "RougeTwo"), ("rougeL", "RougeL"), ("bertscore_f1", "Bert")]

_QUOTES = {"‘": "`", "’": "'", "“": "``", "”": "''", "–": "--", "—": "---",
           "…": "...", " ": " "}


def tex(s: str) -> str:
    s = str(s)
    # straight double quotes -> alternating opening/closing curly quotes
    parts = s.split('"')
    s = "".join(p + ("“" if i % 2 == 0 else "”") for i, p in enumerate(parts[:-1])) + parts[-1]
    for k, v in _QUOTES.items():
        s = s.replace(k, "\x00" + v + "\x01")  # protect from escaping below
    out = []
    for ch in s:
        if ch in "\x00\x01":
            out.append(ch)
        elif ch in "&%$#_{}":
            out.append("\\" + ch)
        elif ch == "~":
            out.append("\\textasciitilde{}")
        elif ch == "^":
            out.append("\\textasciicircum{}")
        elif ch == "\\":
            out.append("\\textbackslash{}")
        elif ord(ch) < 128 or ord(ch) < 256:
            out.append(ch)
        else:  # outside Latin-1: fall back to its closest ASCII form
            out.append(unicodedata.normalize("NFKD", ch).encode("ascii", "ignore").decode())
    s = "".join(out).replace("\x00", "").replace("\x01", "")
    return re.sub(r"\s+", " ", s).strip()


macros = []


def define(name: str, value) -> None:
    macros.append(f"\\newcommand{{\\{name}}}{{{value}}}")


# ---- aggregate scores ------------------------------------------------------
comp = pd.read_csv(os.path.join(CODE, "results", "method_comparison.csv")).set_index("method")
for m, _, short in METHODS:
    for col, mname in METRICS:
        define(f"{mname}{short}", f"{comp.loc[m, col]:.3f}")
        define(f"{mname}{short}Pct", f"{comp.loc[m, col] * 100:.1f}")
for col, mname in METRICS:
    ext, rag, llm = comp.loc["extractive", col], comp.loc["rag", col], comp.loc["llm", col]
    define(f"{mname}RagGain", f"{(rag - ext) / ext * 100:+.1f}\\%")
    define(f"{mname}LlmGain", f"{(llm - ext) / ext * 100:+.1f}\\%")
    define(f"{mname}LlmOverRag", f"{(llm - rag) / rag * 100:+.1f}\\%")

ranking = {col: sorted(["extractive", "rag", "llm"], key=lambda m: -comp.loc[m, col]) for col, _ in METRICS}
define("RankingConsistent", "yes" if len({tuple(v) for v in ranking.values()}) == 1 else "no")
print("ranking per metric:", ranking)

# ---- per-article analysis -----------------------------------------------------
rows = pd.read_csv(os.path.join(CODE, "results", "per_article_summaries.csv"))
define("NumArticles", len(rows))
scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
per = {m: [scorer.score(r, c)["rougeL"].fmeasure for c, r in zip(rows[k], rows["reference_summary"])]
       for m, k, _ in METHODS}
wins = {m: 0 for m, _, _ in METHODS}
for i in range(len(rows)):
    best = max(METHODS, key=lambda t: per[t[0]][i])[0]
    wins[best] += 1
rag_beats_ext = sum(per["rag"][i] > per["extractive"][i] for i in range(len(rows)))
for m, _, short in METHODS:
    define(f"Wins{short}", wins[m])
define("RagBeatsExt", rag_beats_ext)


def words(s):
    return len(str(s).split())


art_words = rows["article"].map(words)
define("AvgArticleWords", f"{art_words.mean():.0f}")
define("AvgRefWords", f"{rows['reference_summary'].map(words).mean():.1f}")
for m, k, short in METHODS:
    w = rows[k].map(words)
    define(f"AvgWords{short}", f"{w.mean():.1f}")
    define(f"Compression{short}", f"{(w / art_words).mean() * 100:.1f}")
    # share of summary bigrams copied verbatim from the article (novelty check)
    def copied(summary, article):
        t = str(summary).lower().split()
        a = str(article).lower().split()
        ab = set(zip(a, a[1:]))
        sb = list(zip(t, t[1:]))
        return sum(b in ab for b in sb) / max(len(sb), 1)
    define(f"Copied{short}", f"{pd.Series([copied(s, a) for s, a in zip(rows[k], rows['article'])]).mean() * 100:.1f}")

# per-article ROUGE-L table for the appendix
lines = []
for i, r in rows.iterrows():
    vals = [per[m][i] for m, _, _ in METHODS]
    best = max(range(3), key=lambda j: vals[j])
    cells = [f"\\textbf{{{v:.3f}}}" if j == best else f"{v:.3f}" for j, v in enumerate(vals)]
    lines.append(f"{i + 1} & \\texttt{{{r['id'][:10]}}} & " + " & ".join(cells) + r" \\")
lines.append("\\bottomrule")
open(os.path.join(OUT, "per_article_table.tex"), "w", encoding="utf8").write("\n".join(lines) + "\n")

# ---- qualitative example ----------------------------------------------------
ex = rows[rows["id"].str.startswith("eeafdc8b")]
ex = ex.iloc[0] if len(ex) else rows.iloc[0]
define("ExampleId", tex(ex["id"]))
define("ExampleRef", tex(ex["reference_summary"]))
define("ExampleExt", tex(ex["extractive_summary"]))
define("ExampleRag", tex(ex["rag_summary"]))
define("ExampleLlm", tex(ex["llm_summary"]))
ex_idx = int(ex.name)
for m, _, short in METHODS:
    define(f"ExampleRougeL{short}", f"{per[m][ex_idx]:.3f}")

# retrieval demo for the same article (loads the real knowledge base)
sys.path.insert(0, CODE)
os.chdir(CODE)
from rag.rag_summarizer import retrieve_exemplars  # noqa: E402

for n, (exm, sim) in enumerate(retrieve_exemplars(ex["article"]), start=1):
    define(f"ExemplarSim{'AB'[n - 1]}", f"{sim:.3f}")
    define(f"ExemplarArticle{'AB'[n - 1]}", tex(exm["article"][:250]) + "\\ldots")
    define(f"ExemplarSummary{'AB'[n - 1]}", tex(exm["reference_summary"]))

# ---- timings from the recorded run log ---------------------------------------
log_path = os.path.join(REPORT, "run_log.txt")
if os.path.exists(log_path):
    # PowerShell's Tee-Object writes UTF-16 and Add-Content appends ANSI, so the
    # log is mixed; dropping NUL bytes leaves readable ASCII for both parts.
    log = open(log_path, "rb").read().replace(b"\x00", b"").decode("latin-1")
    times = re.findall(r"done in ([\d.]+) s", log)
    for name, t in zip(["TimeExt", "TimeLlm", "TimeRag"], times):
        define(name, f"{float(t):.1f}")
        define(name + "PerArticle", f"{float(t) / len(rows):.2f}")
    total = re.search(r"TOTAL ([\d.]+) s", log)
    define("TimeTotal", f"{float(total.group(1)) / 60:.1f}" if total else "--")

open(os.path.join(OUT, "numbers.tex"), "w", encoding="utf8").write("\n".join(macros) + "\n")
print(f"wrote {len(macros)} macros; wins={wins}; rag>ext on {rag_beats_ext}/{len(rows)}")
