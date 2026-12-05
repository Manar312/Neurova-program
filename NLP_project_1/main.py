"""Multilingual NLP app: detect language (Arabic/English) then route to the matching sentiment model.

Usage:
    python main.py                 # interactive loop
    python main.py "text here"     # single text
"""
import sys
from language_detector import LanguageDetector
from Arabic_model import ArabicSentimentModel
from English_model import EnglishSentimentModel


class MultilingualSentimentApp:
    def __init__(self):
        self.detector = LanguageDetector()
        self.models = {"Arabic": ArabicSentimentModel(), "English": EnglishSentimentModel()}

    def analyze(self, text):
        language = self.detector.predict(text)
        sentiment = self.models[language].predict(text)
        return {"User Text": text, "Language": language, "Sentiment Classification": sentiment}

    @staticmethod
    def show(result):
        print(f"User Text: {result['User Text']}")
        print(f"Language: {result['Language']}")
        print(f"Sentiment Classification: {result['Sentiment Classification']}")


def main():
    app = MultilingualSentimentApp()
    if len(sys.argv) > 1:
        app.show(app.analyze(" ".join(sys.argv[1:])))
        return
    print("Enter text (empty line to quit)")
    while True:
        try:
            text = input("\n> ").strip()
        except EOFError:
            break
        if not text:
            break
        app.show(app.analyze(text))


if __name__ == "__main__":
    main()
