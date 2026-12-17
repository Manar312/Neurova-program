import os

import numpy as np
import tensorflow as tf

from train import build_model

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = os.path.join(BASE, "models", "lstm_toxic_fp16.npz")


def load_model():
    # weights are stored in float16 to keep the file small
    model = build_model(50000, 150, np.ones(6))
    stored = np.load(WEIGHTS)
    model.set_weights([stored[k].astype("float32") for k in sorted(stored.files)])
    return model


if __name__ == "__main__":
    m = load_model()
    print("loaded", sum(np.prod(w.shape) for w in m.get_weights()), "weights")
