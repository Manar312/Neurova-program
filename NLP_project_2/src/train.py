import argparse
import json
import math
import os
import time

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from sklearn.metrics import average_precision_score, f1_score

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(BASE, "data", "processed")
MODELS = os.path.join(BASE, "models")
RES = os.path.join(BASE, "results")
MODEL_PATH = os.path.join(MODELS, "lstm_toxic.keras")
STATE_PATH = os.path.join(MODELS, "train_state.json")
HISTORY_PATH = os.path.join(RES, "history.json")

LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]

EMB_DIM = 100
LSTM_UNITS = 64
DENSE_UNITS = 64
BATCH_SIZE = 256
EPOCHS = 4
LR = 1e-3
POS_WEIGHT_CAP = 20.0
CKPT_SECONDS = 25
VAL_SAMPLE = 4000
SEED = 42


@tf.keras.utils.register_keras_serializable()
class WeightedBCE(tf.keras.losses.Loss):
    """BCE with a positive weight per label, row-normalised to keep the scale."""

    def __init__(self, pos_weights, name="weighted_bce", **kwargs):
        super().__init__(name=name, **kwargs)
        self.pos_weights = tf.constant(np.asarray(pos_weights), dtype="float32")
        self.n_labels = float(len(pos_weights))

    def call(self, y_true, y_pred):
        w = tf.where(y_true > 0.5, self.pos_weights, tf.ones_like(y_true))
        w = w * (self.n_labels / tf.reduce_sum(w, axis=1, keepdims=True))
        p = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        bce = -(y_true * tf.math.log(p) + (1.0 - y_true) * tf.math.log(1.0 - p))
        return tf.reduce_mean(bce * w)

    def get_config(self):
        cfg = super().get_config()
        cfg["pos_weights"] = [float(v) for v in np.asarray(self.pos_weights)]
        return cfg


def load_split(name):
    d = np.load(os.path.join(PROC, name + ".npz"))
    return d["X"], d["y"]


def pos_weights(y):
    pos = y.sum(axis=0)
    neg = len(y) - pos
    raw = neg / np.maximum(pos, 1)
    return raw, np.minimum(raw, POS_WEIGHT_CAP)


def build_model(vocab_size, max_len, weights):
    inp = layers.Input(shape=(max_len,), dtype="int32")
    x = layers.Embedding(vocab_size, EMB_DIM, name="embedding")(inp)
    x = layers.SpatialDropout1D(0.2)(x)
    x = layers.LSTM(LSTM_UNITS, dropout=0.2, name="lstm")(x)
    x = layers.Dense(DENSE_UNITS, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(len(LABELS), activation="sigmoid", name="toxicity")(x)
    model = models.Model(inp, out)
    model.compile(optimizer=optimizers.Adam(learning_rate=LR, clipnorm=5.0),
                  loss=WeightedBCE(weights))
    return model


def check(model, X, y, n=VAL_SAMPLE):
    p = model.predict(X[:n], batch_size=512, verbose=0)
    ys = y[:n]
    bce = -np.mean(ys * np.log(np.clip(p, 1e-7, 1)) +
                   (1 - ys) * np.log(np.clip(1 - p, 1e-7, 1)))
    return {"val_bce": float(bce),
            "val_macro_pr_auc": float(average_precision_score(ys, p, average="macro")),
            "val_macro_f1_at_0.5": float(f1_score(ys, (p >= 0.5).astype(int),
                                                 average="macro", zero_division=0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=600.0,
                    help="stop after this many seconds and keep the checkpoint")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--reset", action="store_true")
    args = ap.parse_args()

    os.makedirs(MODELS, exist_ok=True)
    os.makedirs(RES, exist_ok=True)

    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    meta = json.load(open(os.path.join(PROC, "meta.json")))
    raw, weights = pos_weights(y_train)
    print("pos weights raw:", dict(zip(LABELS, np.round(raw, 1))))
    print("pos weights used:", dict(zip(LABELS, np.round(weights, 2))))

    if args.reset:
        for p in (MODEL_PATH, STATE_PATH, HISTORY_PATH):
            if os.path.exists(p):
                os.remove(p)

    if os.path.exists(MODEL_PATH) and os.path.exists(STATE_PATH):
        model = tf.keras.models.load_model(MODEL_PATH)
        state = json.load(open(STATE_PATH))
        history = json.load(open(HISTORY_PATH)) if os.path.exists(HISTORY_PATH) else []
        print(f"resume at epoch {state['epoch']} step {state['step']}")
    else:
        model = build_model(meta["max_words"], meta["max_len"], weights)
        state = {"epoch": 0, "step": 0}
        history = []
        model.summary()

    steps = math.ceil(len(X_train) / BATCH_SIZE)
    t0 = last_save = time.time()

    for epoch in range(state["epoch"], args.epochs):
        order = np.random.RandomState(SEED + epoch).permutation(len(X_train))
        total, seen = 0.0, 0
        step = state["step"] if epoch == state["epoch"] else 0
        while step < steps:
            idx = order[step * BATCH_SIZE:(step + 1) * BATCH_SIZE]
            loss = model.train_on_batch(X_train[idx], y_train[idx])
            total += float(loss) * len(idx)
            seen += len(idx)
            step += 1
            state = {"epoch": epoch, "step": step}

            if time.time() - last_save > CKPT_SECONDS:
                model.save(MODEL_PATH)
                json.dump(state, open(STATE_PATH, "w"))
                last_save = time.time()
            if time.time() - t0 > args.budget:
                model.save(MODEL_PATH)
                json.dump(state, open(STATE_PATH, "w"))
                print(f"stopped at epoch {epoch} step {step}/{steps}")
                return

        entry = {"epoch": epoch + 1, "train_loss_weighted": total / max(seen, 1),
                 **check(model, X_val, y_val)}
        history.append(entry)
        print(json.dumps(entry))
        model.save(MODEL_PATH)
        json.dump({"epoch": epoch + 1, "step": 0}, open(STATE_PATH, "w"))
        json.dump(history, open(HISTORY_PATH, "w"), indent=2)
        state = {"epoch": epoch + 1, "step": 0}
        last_save = time.time()

    print("done")


if __name__ == "__main__":
    main()
