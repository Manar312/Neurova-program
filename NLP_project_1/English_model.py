"""English sentiment model: TF-IDF (1-2 grams) + Logistic Regression (classical)."""
import joblib
import os
from Preprocessing_pipeline import preprocess_english  # noqa: F401  (needed to unpickle)

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "English_model_weights.pkl")


class EnglishSentimentModel:
    def __init__(self, path=WEIGHTS):
        self.pipeline = joblib.load(path)

    def predict(self, text):
        return "Positive" if self.pipeline.predict([text])[0] == 1 else "Negative"
