# Toxic comment classification with an LSTM

Multi-label classification of Wikipedia comments into six toxicity labels
(`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`) with an
Embedding + LSTM network in TensorFlow/Keras.

## Data

Jigsaw Toxic Comment Classification Challenge, `train.csv` (159,571 comments).
Download it from
<https://www.kaggle.com/datasets/julian3833/jigsaw-toxic-comment-classification-challenge>
and put it in `data/train.csv`. It is not included in the archive.

## Results

Held-out test split, 15,958 comments. Thresholds are tuned on the validation split and applied
once to the test split.

| label | positives | P | R | F1 | ROC-AUC | PR-AUC | tuned thr | F1 tuned |
|---|---|---|---|---|---|---|---|---|
| toxic | 1531 | 0.743 | 0.844 | 0.790 | 0.971 | 0.880 | 0.66 | 0.803 |
| severe_toxic | 158 | 0.219 | 0.911 | 0.353 | 0.988 | 0.437 | 0.77 | 0.462 |
| obscene | 846 | 0.651 | 0.915 | 0.761 | 0.986 | 0.869 | 0.84 | 0.787 |
| threat | 48 | 0.000 | 0.000 | 0.000 | 0.956 | 0.056 | 0.33 | 0.093 |
| insult | 788 | 0.560 | 0.890 | 0.687 | 0.980 | 0.783 | 0.81 | 0.720 |
| identity_hate | 140 | 0.125 | 0.593 | 0.207 | 0.962 | 0.179 | 0.62 | 0.234 |

Macro F1 0.466 and micro F1 0.664 at 0.5, macro 0.516 and micro 0.678 with tuned thresholds.

## Model

```
Input(150) -> Embedding(50000, 100) -> SpatialDropout1D(0.2) -> LSTM(64, dropout=0.2)
           -> Dense(64, relu) -> Dropout(0.3) -> Dense(6, sigmoid)
```

5,046,790 parameters. Loss is binary cross entropy with a positive weight per label
(negatives/positives, capped at 20). Adam at 1e-3, gradient clipping at 5, batch 256, 4 epochs.

## Preprocessing

Lowercase, strip HTML, replace URLs with `url` and IP addresses with `ip`, reduce runs of three or
more repeated characters to two. Tokenize with `[a-z]+(?:'[a-z]+)?` so contractions stay one token.
Vocabulary of 50,000 tokens built from the training split only, minimum frequency 3 (out of
vocabulary: 1.5% train, 2.2% validation, 2.3% test). Sequences padded or truncated to 150 tokens,
which covers about 90% of the comments. Split 80/10/10, stratified on the label combination:
127,655 / 15,958 / 15,958.

## Files

```
src/preprocess.py    cleaning, tokenization, vocabulary, split, padding
src/train.py         model, weighted loss, training loop with checkpoints
src/evaluate.py      test metrics, threshold tuning, figures
src/load_weights.py  rebuild the model and load models/lstm_toxic_fp16.npz
models/              weights (float16) and training state
results/             metrics, history, predictions
figures/             training curves, PR and ROC curves, distributions
```

The weights ship as float16 (9 MB) instead of the full 20 MB model file. `src/load_weights.py`
rebuilds the network and loads them; predictions differ by at most 8e-4 from the float32 model.

## Run

```
pip install -r requirements.txt
python src/preprocess.py
python src/train.py --epochs 4
python src/evaluate.py
```

`train.py` saves a checkpoint every 25 seconds and resumes from it, so a long run can be stopped
and restarted with `--budget` seconds per call.

## Limits

- Trained from scratch without pretrained embeddings, so the rare labels suffer. `threat` has 478
  positives in the whole file and 48 in the test split: ranking works (ROC-AUC 0.956) but the
  decision threshold cannot make up for that little data (PR-AUC 0.056).
- 10% of comments are longer than 150 tokens and are cut.
- Validation loss went up in the fourth epoch while training loss kept falling, so training stops
  there.
