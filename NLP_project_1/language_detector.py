"""Language classifier wrapper (Arabic vs English)."""
import joblib
import os
from Preprocessing_pipeline import preprocess_language  # noqa: F401

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Language_classifier_weights.pkl")


class LanguageDetector:
    def __init__(self, path=WEIGHTS):
        self.pipeline = joblib.load(path)

    def predict(self, text):
        return "Arabic" if self.pipeline.predict([text])[0] == "ar" else "English"
