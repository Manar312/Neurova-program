import json
import os
import re
from collections import Counter

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
OUT = os.path.join(DATA, "processed")
RES = os.path.join(BASE, "results")

LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]

MAX_LEN = 150
MAX_WORDS = 50000
MIN_COUNT = 3
SEED = 42

URL_RE = re.compile(r"https?://\S+|www\.\S+")
IP_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
HTML_RE = re.compile(r"<[^>]+>")
REPEAT_RE = re.compile(r"(.)\1{2,}")
TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")


def clean(text):
    text = text.lower()
    text = HTML_RE.sub(" ", text)
    text = URL_RE.sub(" url ", text)
    text = IP_RE.sub(" ip ", text)
    text = REPEAT_RE.sub(r"\1\1", text)
    return text


def tokens(text):
    return TOKEN_RE.findall(clean(text))


def split(y, seed=SEED):
    # stratified on the label combination, rare combinations pooled together
    rng = np.random.RandomState(seed)
    combo = np.array(["-".join(str(v) for v in row) for row in y])
    counts = Counter(combo)
    key = np.array([c if counts[c] >= 30 else "rare" for c in combo])

    tr, va, te = [], [], []
    for k in np.unique(key):
        idx = np.where(key == k)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_val = max(1, int(round(0.1 * n)))
        n_test = max(1, int(round(0.1 * n)))
        va.extend(idx[:n_val])
        te.extend(idx[n_val:n_val + n_test])
        tr.extend(idx[n_val + n_test:])
    return np.sort(np.array(tr)), np.sort(np.array(va)), np.sort(np.array(te))


def pad(seqs, max_len=MAX_LEN):
    out = np.zeros((len(seqs), max_len), dtype="int32")
    for i, s in enumerate(seqs):
        s = s[:max_len]
        out[i, :len(s)] = s
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(RES, exist_ok=True)

    df = pd.read_csv(os.path.join(DATA, "train.csv"))
    y = df[LABELS].values.astype("float32")
    print("rows:", len(df))
    print("positives:", {l: int(df[l].sum()) for l in LABELS})

    lengths = df["comment_text"].map(lambda t: len(tokens(t))).values
    stats = {
        "rows": int(len(df)),
        "label_positives": {l: int(df[l].sum()) for l in LABELS},
        "label_rates": {l: round(float(df[l].mean()), 5) for l in LABELS},
        "comments_with_any_label": int((y.sum(axis=1) > 0).sum()),
        "comments_clean": int((y.sum(axis=1) == 0).sum()),
        "labels_per_toxic_comment": {
            str(k): int(v) for k, v in
            pd.Series(y.sum(axis=1)[y.sum(axis=1) > 0]).value_counts().sort_index().items()
        },
        "duplicate_comments": int(df["comment_text"].duplicated().sum()),
        "empty_after_cleaning": int(sum(1 for t in df["comment_text"] if not tokens(t))),
        "word_length": {
            "mean": round(float(np.mean(lengths)), 2),
            "median": float(np.median(lengths)),
            "p90": float(np.percentile(lengths, 90)),
            "p95": float(np.percentile(lengths, 95)),
            "p99": float(np.percentile(lengths, 99)),
            "max": int(np.max(lengths)),
            "share_over_150": round(float(np.mean(lengths > MAX_LEN)), 4),
        },
    }

    train_idx, val_idx, test_idx = split(y)
    print("split:", len(train_idx), len(val_idx), len(test_idx))

    # vocabulary from the training split only
    counter = Counter()
    for text in df["comment_text"].values[train_idx]:
        counter.update(tokens(text))

    vocab = {"<pad>": 0, "<unk>": 1}
    for word, cnt in counter.most_common():
        if cnt < MIN_COUNT or len(vocab) >= MAX_WORDS:
            break
        vocab[word] = len(vocab)
    print("vocab:", len(vocab), "unique tokens:", len(counter))

    X = pad([[vocab.get(t, 1) for t in tokens(text)] for text in df["comment_text"].values])

    oov = {}
    for name, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        n_tok = n_oov = 0
        for i in idx:
            toks = tokens(df["comment_text"].values[i])
            n_tok += len(toks)
            n_oov += sum(1 for t in toks if t not in vocab)
        oov[name] = round(n_oov / max(n_tok, 1), 5)
    stats["oov_rate"] = oov
    stats["vocab_size"] = len(vocab)
    stats["vocab_tokens_seen"] = len(counter)

    for name, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        np.savez_compressed(os.path.join(OUT, name + ".npz"), X=X[idx], y=y[idx], idx=idx)
        stats[name + "_label_rates"] = {
            l: round(float(y[idx][:, j].mean()), 5) for j, l in enumerate(LABELS)
        }

    json.dump(vocab, open(os.path.join(OUT, "vocab.json"), "w"))
    json.dump({"max_len": MAX_LEN, "max_words": MAX_WORDS, "min_count": MIN_COUNT,
               "labels": LABELS, "seed": SEED},
              open(os.path.join(OUT, "meta.json"), "w"), indent=2)
    json.dump(stats, open(os.path.join(RES, "eda_stats.json"), "w"), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
