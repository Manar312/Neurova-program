import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)

import tensorflow as tf

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(BASE, "data", "processed")
RES = os.path.join(BASE, "results")
FIG = os.path.join(BASE, "figures")
MODEL_PATH = os.path.join(BASE, "models", "lstm_toxic.keras")

LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
SHORT = ["toxic", "severe", "obscene", "threat", "insult", "id_hate"]


def load_split(name):
    d = np.load(os.path.join(PROC, name + ".npz"))
    return d["X"], d["y"]


def metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    rows = {}
    for j, label in enumerate(LABELS):
        precision, recall, f1, _ = precision_recall_fscore_support(
            y[:, j], pred[:, j], average="binary", zero_division=0)
        rows[label] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "roc_auc": float(roc_auc_score(y[:, j], p[:, j])),
            "pr_auc": float(average_precision_score(y[:, j], p[:, j])),
            "support": int(y[:, j].sum()),
        }
    for name, avg in (("_micro", "micro"), ("_macro", "macro")):
        pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average=avg, zero_division=0)
        rows[name] = {"precision": float(pr), "recall": float(rc), "f1": float(f1)}
    return rows


def tune(y, p, grid=np.arange(0.05, 0.96, 0.01)):
    out = {}
    for j, label in enumerate(LABELS):
        best_f1, best_t = -1.0, 0.5
        for t in grid:
            _, _, f1, _ = precision_recall_fscore_support(
                y[:, j], (p[:, j] >= t).astype(int), average="binary", zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        out[label] = best_t
    return out


def main():
    os.makedirs(RES, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)

    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    X_val, y_val = load_split("val")
    X_test, y_test = load_split("test")
    p_val = model.predict(X_val, batch_size=512, verbose=0)
    p_test = model.predict(X_test, batch_size=512, verbose=0)
    np.savez_compressed(os.path.join(RES, "predictions.npz"),
                        p_val=p_val, y_val=y_val, p_test=p_test, y_test=y_test)

    th = tune(y_val, p_val)
    at_half = metrics(y_test, p_test, 0.5)
    tuned = metrics(y_test, p_test, np.array([th[l] for l in LABELS])[None, :])

    json.dump({"thresholds_at_0.5": at_half, "thresholds_tuned": tuned,
               "per_label_thresholds": th, "test_rows": int(len(y_test)),
               "val_rows": int(len(y_val))},
              open(os.path.join(RES, "test_metrics.json"), "w"), indent=2)

    rows = []
    for label in LABELS:
        a, b = at_half[label], tuned[label]
        rows.append({"label": label, "support": a["support"],
                     "precision@0.5": round(a["precision"], 4),
                     "recall@0.5": round(a["recall"], 4),
                     "f1@0.5": round(a["f1"], 4),
                     "roc_auc": round(a["roc_auc"], 4),
                     "pr_auc": round(a["pr_auc"], 4),
                     "threshold": round(th[label], 2),
                     "precision_tuned": round(b["precision"], 4),
                     "recall_tuned": round(b["recall"], 4),
                     "f1_tuned": round(b["f1"], 4)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "per_label_metrics.csv"), index=False)
    print(df.to_string(index=False))
    print("macro @0.5", at_half["_macro"], "micro @0.5", at_half["_micro"])
    print("macro tuned", tuned["_macro"], "micro tuned", tuned["_micro"])

    hist = pd.DataFrame(json.load(open(os.path.join(RES, "history.json"))))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(hist["epoch"], hist["train_loss_weighted"], marker="o", label="train loss")
    axes[0].plot(hist["epoch"], hist["val_bce"], marker="s", label="validation BCE")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(hist["epoch"], hist["val_macro_pr_auc"], marker="o", label="macro PR-AUC")
    axes[1].plot(hist["epoch"], hist["val_macro_f1_at_0.5"], marker="s", label="macro F1 @0.5")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("score")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "training_history.png"), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for j, label in enumerate(LABELS):
        ax = axes[j // 3][j % 3]
        prec, rec, _ = precision_recall_curve(y_test[:, j], p_test[:, j])
        ap = average_precision_score(y_test[:, j], p_test[:, j])
        ax.plot(rec, prec, lw=1.6)
        ax.axhline(y_test[:, j].mean(), color="grey", ls="--", lw=1)
        ax.set_title(f"{label} (AP = {ap:.3f})")
        ax.set_xlabel("recall")
        ax.set_ylabel("precision")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "precision_recall_curves.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    for j, label in enumerate(LABELS):
        fpr, tpr, _ = roc_curve(y_test[:, j], p_test[:, j])
        ax.plot(fpr, tpr, lw=1.5,
                label=f"{label} ({roc_auc_score(y_test[:, j], p_test[:, j]):.3f})")
    ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=1)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "roc_curves.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    grid = np.arange(0.05, 0.96, 0.01)
    for j, label in enumerate(LABELS):
        f1s = [precision_recall_fscore_support(
                   y_test[:, j], (p_test[:, j] >= t).astype(int),
                   average="binary", zero_division=0)[2] for t in grid]
        ax.plot(grid, f1s, lw=1.5, label=label)
        ax.axvline(th[label], color="grey", lw=0.6, ls=":")
    ax.set_xlabel("decision threshold")
    ax.set_ylabel("F1")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "f1_vs_threshold.png"), dpi=150)
    plt.close(fig)

    stats = json.load(open(os.path.join(RES, "eda_stats.json")))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    counts = [stats["label_positives"][l] for l in LABELS]
    axes[0].bar(SHORT, counts, color="#4C72B0")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("positive comments (log scale)")
    for i, c in enumerate(counts):
        axes[0].text(i, c * 1.15, str(c), ha="center", fontsize=7)
    per = stats["labels_per_toxic_comment"]
    keys = sorted(per, key=lambda k: float(k))
    axes[1].bar(keys, [per[k] for k in keys], color="#DD8452")
    axes[1].set_xlabel("number of labels on a toxic comment")
    axes[1].set_ylabel("comments")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "label_distribution.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    X_train = np.load(os.path.join(PROC, "train.npz"))["X"]
    n_words = (X_train > 1).sum(axis=1)
    ax.hist(np.clip(n_words, 0, 300), bins=60, color="#55A868")
    ax.axvline(150, color="black", ls="--", lw=1, label="max_len = 150")
    ax.set_xlabel("tokens per comment (clipped at 300)")
    ax.set_ylabel("comments")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "length_distribution.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
