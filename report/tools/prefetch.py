"""Warm-up: downloads every model + dataset slice main.py needs, so the recorded run is clean.
Loads each component exactly the way the project code does, so only the needed files are fetched."""
import nltk
from bert_score import score
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from transformers import pipeline

for split in ("test[:25]", "train[:150]"):
    load_dataset("abisee/cnn_dailymail", "3.0.0", split=split)
    print("dataset ok:", split)

for pkg in ("punkt", "punkt_tab"):
    nltk.download(pkg, quiet=True)
print("nltk ok")

pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
print("distilbart ok")
pipeline("text2text-generation", model="google/flan-t5-base")
print("flan-t5 ok")
SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
print("minilm ok")
score(["a test"], ["a test"], lang="en", verbose=False)
print("bertscore ok")
