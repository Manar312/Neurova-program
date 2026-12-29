# Toxic comment classification with an LSTM

Multi-label classification of Wikipedia comments into six toxicity labels
(`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`) with an
Embedding + LSTM network in TensorFlow/Keras. `toxic_comment_lstm.ipynb` is the
implementation: data, preprocessing, split, imbalance handling, model, training and
evaluation in one notebook.

## Data

Jigsaw Toxic Comment Classification Challenge, `train.csv`, 159,571 comments. The notebook
downloads it with `kagglehub`:

<https://www.kaggle.com/datasets/julian3833/jigsaw-toxic-comment-classification-challenge>

The labels are heavily unbalanced: 89.8% of the comments carry no label at all, `threat` has 478
positives in the whole file and `identity_hate` 1,405, against 15,294 for `toxic`.

## Results

Held-out test split, 15,958 comments. One threshold per label is chosen on the validation split by
exact F1 and then applied once to the test split.

| label | positives | P | R | F1 | ROC-AUC | PR-AUC | threshold |
|---|---|---|---|---|---|---|---|
| toxic | 1531 | 0.813 | 0.742 | 0.776 | 0.968 | 0.860 | 0.756 |
| severe_toxic | 158 | 0.443 | 0.519 | 0.478 | 0.988 | 0.463 | 0.987 |
| obscene | 846 | 0.746 | 0.825 | 0.783 | 0.987 | 0.873 | 0.755 |
| threat | 48 | 0.523 | 0.479 | 0.500 | 0.981 | 0.489 | 0.987 |
| insult | 788 | 0.662 | 0.741 | 0.699 | 0.976 | 0.758 | 0.800 |
| identity_hate | 140 | 0.369 | 0.514 | 0.430 | 0.970 | 0.364 | 0.935 |

At a flat 0.5 threshold: macro F1 0.568, micro F1 0.680 (macro P 0.459, R 0.807).
With the tuned thresholds: macro F1 0.611, micro F1 0.726 (macro P 0.593, R 0.637).
Macro ROC-AUC 0.978 and macro PR-AUC 0.635 do not depend on the threshold.

## Model

```
Input(150) -> Embedding(30000, 100) -> SpatialDropout1D(0.2)
           -> LSTM(64, dropout=0.2, return_sequences=True)
           -> concat(GlobalMaxPooling1D, GlobalAveragePooling1D)
           -> Dense(64, relu) -> Dropout(0.3) -> Dense(6)   logits
```

3,050,886 parameters. The loss is a BCEWithLogits loss with one positive weight per label, set to
negatives/positives of the oversampled training set (no cap): toxic 3.6, severe_toxic 12.8,
obscene 5.5, threat 16.8, insult 5.6, identity_hate 13.5. Adam at 1e-3 with gradient clipping at
5, batch 256, at most 7 epochs. Early stopping monitors macro PR-AUC on the validation split with
patience 3 and restores the best weights, which was epoch 5 (0.6236).

## Preprocessing

Lowercase, strip HTML, replace URLs with `url` and IP addresses with `ip`, reduce runs of three or
more repeated characters to two. Tokenize with `[a-z]+(?:'[a-z]+)?` so contractions stay one token.
Vocabulary of 30,000 tokens built from the training split only, minimum frequency 3. Sequences
padded or truncated to 150 tokens, which cuts 10.1% of the comments (mean 66.6 tokens, median 35,
p90 151). Split 80/10/10, stratified on the label combination: 127,655 / 15,958 / 15,958.

## Imbalance handling

Rows that carry a rare label are repeated with replacement until every label reaches 0.6 times the
positive count of the largest label. Comments carry several labels at once, so repeating a row for
one label grows the others too: the training split goes from 127,655 to 148,509 rows, and
`threat` from 386 to 8,321 positives. Validation and test are not touched.

## Files

```
toxic_comment_lstm.ipynb   the implementation and the run behind the results above
requirements.txt           python packages
data/                      train.csv for local runs (not included)
Report_1_Initialization_Methods.pdf  first report
Report_2_ReLU_Family.pdf             second report
```

## Run

Open `toxic_comment_lstm.ipynb` in Colab with a GPU runtime and run all the cells. Colab already
has TensorFlow and `kagglehub`, so nothing needs installing. Locally:

```
pip install -r requirements.txt kagglehub
```

then run the notebook in order.

## Limits

- The probabilities are not calibrated. The positive weights push the raw scores high, which is why
  the tuned thresholds sit between 0.75 and 0.99. The score ranks comments; it is not a confidence.
- `threat` has 478 positives in the whole file and 48 in the test split. Ranking works (ROC-AUC
  0.981) but precision and recall are limited by how little data there is.
- `identity_hate` is the weakest label (F1 0.430, PR-AUC 0.364) with 1,405 positives overall.
- Validation PR-AUC peaks at epoch 5 and falls afterwards, so training stops there. More epochs
  alone do not help; the next step would be pretrained embeddings instead of embeddings learned
  from scratch.
- 10% of the comments are longer than 150 tokens and are cut.
