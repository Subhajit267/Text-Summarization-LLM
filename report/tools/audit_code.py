"""Audit checks for claims the report makes about the code. Run from code/ with the venv."""
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.getcwd())

from transformers import AutoConfig, AutoTokenizer, GenerationConfig  # noqa: E402

# 1. What decoding does each generator really use?
for name in ("sshleifer/distilbart-cnn-12-6", "google/flan-t5-base"):
    cfg = AutoConfig.from_pretrained(name)
    try:
        gen = GenerationConfig.from_pretrained(name)
    except Exception:
        gen = None
    print(f"\n== {name}")
    print("  task_specific_params.summarization:", (cfg.task_specific_params or {}).get("summarization"))
    if gen is not None:
        print("  generation_config: num_beams=%s length_penalty=%s no_repeat_ngram_size=%s max_length=%s min_length=%s"
              % (gen.num_beams, gen.length_penalty, gen.no_repeat_ngram_size, gen.max_length, gen.min_length))
    tok = AutoTokenizer.from_pretrained(name)
    print("  tokenizer.model_max_length:", tok.model_max_length)

# 2. Do the RAG prompts really stay under FLAN-T5's 512-token limit?
from data.loader import load_articles  # noqa: E402
from rag.rag_summarizer import _build_prompt, retrieve_exemplars  # noqa: E402

tok = AutoTokenizer.from_pretrained("google/flan-t5-base")
rows = load_articles(num_samples=25, split="test")
lengths = []
for r in rows:
    exemplars = [ex for ex, _ in retrieve_exemplars(r["article"])]
    lengths.append(len(tok(_build_prompt(r["article"], exemplars))["input_ids"]))
print("\n== RAG prompt token lengths (limit 512)")
print("  min=%d max=%d mean=%.1f over512=%d" % (min(lengths), max(lengths), sum(lengths) / len(lengths),
                                                 sum(l > 512 for l in lengths)))

# 3. Are train (knowledge base) and test (evaluation) ids really disjoint?
kb = load_articles(num_samples=150, split="train")
print("\n== train/test overlap:", len({r["id"] for r in kb} & {r["id"] for r in rows}))
print("   duplicate article text overlap:", len({r["article"] for r in kb} & {r["article"] for r in rows}))

# 4. Does sumy need NLTK punkt data that a fresh install would not have?
import nltk  # noqa: E402
for res in ("tokenizers/punkt", "tokenizers/punkt_tab"):
    try:
        nltk.data.find(res)
        print("nltk resource present:", res)
    except LookupError:
        print("nltk resource MISSING:", res)
print("nltk data paths:", nltk.data.path[:3])
