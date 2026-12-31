# Week 2 notes

Goal: train two simple models and compare them on the validation split.
Do not use the test split until Week 4.

## 1. What I built

- Input text: subject + body, lower case.
- Features: TF-IDF with one-word and two-word phrases, words in at least 2 tickets.
- Label: urgent (High + Critical) = 1, not urgent (Low + Medium) = 0.
- Model 1: Logistic Regression.
- Model 2: Multinomial Naive Bayes.
- Training split: 3,218 tickets. Validation split: 374 tickets.

## 2. Results on validation

| Features | Model | Accuracy | Precision (urgent) | Recall (urgent) | F1 (urgent) | False alarms | Missed urgent |
|---|---|---:|---:|---:|---:|---:|---:|
| Raw text | TF-IDF + Logistic Regression | 0.909 | 0.944 | 0.814 | 0.874 | 7 | 27 |
| Raw text | TF-IDF + Naive Bayes | 0.904 | 0.936 | 0.807 | 0.867 | 8 | 28 |
| Leak words removed | TF-IDF + Logistic Regression | 0.906 | 0.937 | 0.814 | 0.871 | 8 | 27 |
| Leak words removed | TF-IDF + Naive Bayes | 0.898 | 0.928 | 0.800 | 0.859 | 9 | 29 |

Full report: [reports/week2_results.md](../reports/week2_results.md)

## 3. Answers to the three questions

1. **Can the model tell urgent tickets from not urgent tickets?**
   Yes, on validation. Logistic Regression gets 0.909 accuracy and 0.874 F1
   for "urgent". Naive Bayes is a little lower.
2. **How many false alarms does it make?**
   The best model marks 7 not-urgent tickets as urgent. When it says "urgent",
   it is right 94.4% of the time. It misses 27 urgent tickets.
3. **Does it still work when leak words are removed?**
   Yes. The F1 for Logistic Regression drops from 0.874 to 0.871 when "urgent",
   "asap", "priority", and "critical" are removed. That is a small drop. The
   model learns more than the keywords.

## 4. Label leak check

- Leak words: urgent, asap, priority, critical.
- Train tickets with a leak word: 608 of 3,218 (18.9%).
- Validation tickets with a leak word: 84 of 374 (22.5%).
- Week 1 counted 487 of 3,218 (15.1%) for three words (priority, critical,
  urgent). This count adds "asap".
- After removing the leak words, the scores stay close. Report both scores.

## 5. Choice for Week 3

Use **TF-IDF + Logistic Regression** on text with leak words removed. It has
almost the same score as the raw-text model and it does not depend on the leak
words. The validation split is small (374 tickets), so small differences are
noisy.

## 6. Result for the resume (Week 4)

- Test accuracy: ____
- Test F1 for "urgent": ____
- Live link: ____
