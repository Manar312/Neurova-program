"""Arabic sentiment model: TF-IDF (word 1-2 grams) + Logistic Regression (classical)."""
import joblib
import os
from Preprocessing_pipeline import preprocess_arabic  # noqa: F401  (needed to unpickle)

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Arabic_model_weights.pkl")


class ArabicSentimentModel:
    def __init__(self, path=WEIGHTS):
        self.pipeline = joblib.load(path)

    def predict(self, text):
        return str(self.pipeline.predict([text])[0]).capitalize()
