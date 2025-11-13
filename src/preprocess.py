import os
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import csv
from collections import Counter
import numpy as np

from .utils import normalize_text, set_seed

_USE_NLTK = False
try:
    import nltk
    from nltk.tokenize import word_tokenize

    try:
        nltk.data.find("tokenizers/punkt")
        nltk.data.find("tokenizers/punkt_tab/english")
        _USE_NLTK = True
    except LookupError:
        _USE_NLTK = False
except Exception:
    _USE_NLTK = False

def _tokenize(s):
    s = normalize_text(s)
    if not s:
        return []
    if _USE_NLTK:
        try:
            return [w for w in word_tokenize(s) if w.strip()]
        except Exception:
            return [w for w in s.split() if w.strip()]
    return [w for w in s.split() if w.strip()]

def read_kaggle_csv(csv_path):
    texts, labels = [], []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            review = row.get("review", "")
            sentiment = row.get("sentiment", "")
            if not review or not sentiment:
                continue
            y = 1 if sentiment.strip().lower().startswith("pos") else 0
            texts.append(review)
            labels.append(y)
    return texts, labels

def build_vocab(texts, top_k = 10000):
    counter = Counter()
    for t in texts:
        toks = _tokenize(t)
        counter.update(toks)
    vocab = {"<PAD>": 0, "<OOV>": 1}
    for i, (tok, _) in enumerate(counter.most_common(top_k - 2), start=2):
        vocab[tok] = i
    return vocab

def texts_to_ids(texts, vocab, max_len):
    arr = np.zeros((len(texts), max_len), dtype=np.int64)
    oov = vocab.get("<OOV>", 1)
    for i, t in enumerate(texts):
        toks = _tokenize(t)
        ids = [vocab.get(tok, oov) for tok in toks[:max_len]]
        if len(ids) < max_len:
            ids = ids + [0] * (max_len - len(ids))
        arr[i, :] = np.array(ids[:max_len], dtype=np.int64)
    return arr

def train_test_load(data_root, seq_len, seed = 42):
    set_seed(seed)
    data_root = Path(data_root)
    kaggle_csv = data_root / "IMDB Dataset.csv"

    if kaggle_csv.exists():
        texts, labels = read_kaggle_csv(kaggle_csv)
        mid = len(texts) // 2
        X_train, y_train = texts[:mid], labels[:mid]
        X_test, y_test   = texts[mid:], labels[mid:]
    else:
        raise FileNotFoundError(f"Dataset not found. Please provide the Kaggle IMDB dataset CSV at {kaggle_csv}.")

    vocab = build_vocab(X_train, top_k=10000)
    Xtr_ids = texts_to_ids(X_train, vocab, max_len=seq_len)
    Xte_ids = texts_to_ids(X_test, vocab, max_len=seq_len)
    ytr = np.array(y_train, dtype=np.int64)
    yte = np.array(y_test, dtype=np.int64)

    stats = {
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "avg_train_len": float(np.mean([len(normalize_text(t).split()) for t in X_train])),
        "avg_test_len": float(np.mean([len(normalize_text(t).split()) for t in X_test])),
        "vocab_size": int(len(vocab)),
    }
    return (Xtr_ids, ytr), (Xte_ids, yte), vocab, stats