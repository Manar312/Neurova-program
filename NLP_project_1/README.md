# NLP Project 1: Multilingual Language Detection + Sentiment Analysis (Classical NLP)

Pipeline: user text -> **language detector** (Arabic / English) -> routed to the **Arabic** or **English** sentiment model.
Only classical NLP and classical ML (no Transformers, no deep learning).

The app prints exactly three things: `User Text`, `Language`, `Sentiment Classification`.

## Files
| File | Purpose |
|---|---|
| `Preprocessing_pipeline.py` | Cleaning, normalisation, stop-words, light stemming, negation marking (Arabic + English + language-ID) |
| `English_model.py` / `Arabic_model.py` | Load the weights and predict sentiment |
| `Training_english_model.ipynb`, `Training_arabic_model.ipynb`, `Training_language_classifier.ipynb` | Training + evaluation (already executed, outputs saved) |
| `English_model_weights.pkl`, `Arabic_model_weights.pkl`, `Language_classifier_weights.pkl` | Trained models |
| `language_detector.py`, `main.py` | Language wrapper and the full app |
| `screenshots/` | Confusion matrices and app output |

## Methods
- **Preprocessing**: lowercase, strip URLs/HTML/punctuation/digits/emojis, stop-word removal (negations kept), light stemming.
  Arabic: remove diacritics and tatweel, normalise alef/ya/ta-marbuta, collapse repeated letters, strip "ال" prefixes. Both: negation marking (`NOT_` prefix on the next 2 words).
- **Features**: TF-IDF. Sentiment models use word 1-2 grams; the language detector uses character 1-3 grams.
- **Classifiers**: Logistic Regression (sentiment), Multinomial Naive Bayes (language).

## Results (20% hold-out)
| Model | Dataset | Accuracy |
|---|---|---|
| Language classifier | Arabic reviews + IMDB sentences | 98.6% |
| English sentiment (positive/negative) | IMDB movie reviews, 25K (24,904 unique) | 90.4% |
| Arabic sentiment (negative/neutral/positive) | Arabic Customer Reviews (Final_Data.csv, 38,908 unique reviews) | 83.0% (87.2% on positive vs negative only) |

The neutral class is only ~5% of the Arabic data, so the model rarely predicts it (low neutral recall).

## Run
```
pip install -r requirements.txt
python main.py                  # interactive
python main.py "الخدمة ممتازة"   # single text
```
Re-train by running the three notebooks (from this folder).

## Datasets
Both are the Kaggle files named in the project brief:
- Arabic: `mohamedramadan2040/arabic-customer-reviews`: `data/Final_Data.csv`, columns `review_description`, `rating` (negative/neutral/positive), `company`. 40,046 rows, 3 classes.
- English: `mwallerphunware/imbd-movie-reviews-for-binary-sentimentanalysis`: `data/MovieReviewTrainingDatabase.csv`, columns `sentiment` (Positive/Negative), `review`. 25,000 rows, balanced.
- Duplicates are dropped before training.

