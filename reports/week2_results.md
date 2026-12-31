# Week 2 model results

Two simple text models were trained on the train split and compared on the
validation split. The test split was not used in Week 2.

- Input: subject + body, lower case.
- Features: TF-IDF, one-word and two-word phrases, words in at least 2 tickets.
- Label: urgent (High + Critical) = 1, not urgent (Low + Medium) = 0.
- Leak words removed: urgent, asap, priority, critical.
- Train tickets with leak words: 608 of 3,218 (18.9%).
- Validation tickets with leak words: 84 of 374 (22.5%).
- Validation tickets: 374.

## Results on validation

| Features | Model | Accuracy | Precision (urgent) | Recall (urgent) | F1 (urgent) | False alarms | Missed urgent |
|---|---|---:|---:|---:|---:|---:|---:|
| Raw text | TF-IDF + Logistic Regression | 0.909 | 0.944 | 0.814 | 0.874 | 7 | 27 |
| Raw text | TF-IDF + Naive Bayes | 0.904 | 0.936 | 0.807 | 0.867 | 8 | 28 |
| Leak words removed | TF-IDF + Logistic Regression | 0.906 | 0.937 | 0.814 | 0.871 | 8 | 27 |
| Leak words removed | TF-IDF + Naive Bayes | 0.898 | 0.928 | 0.800 | 0.859 | 9 | 29 |

## How to read the table

- **Precision (urgent):** when the model says urgent, how often it is right.
  A low value means many false alarms.
- **Recall (urgent):** how many real urgent tickets the model finds.
  A low value means many urgent tickets are missed.
- **False alarms:** not-urgent tickets marked urgent.
- **Missed urgent:** urgent tickets marked not urgent.

## Notes

- Best model on validation by F1 (urgent): **TF-IDF + Logistic Regression** with **raw text** (F1 0.874).
- Best raw-text model: TF-IDF + Logistic Regression (F1 0.874).
- Best cleaned-text model: TF-IDF + Logistic Regression (F1 0.871).
- F1 drop after removing leak words: 0.003.
- The validation split is small (374 tickets), so small score differences
  are noisy. Use the test split once, at the end of Week 4.
