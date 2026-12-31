# IT Ticket Priority Classifier

Predict whether an IT helpdesk ticket is urgent from its subject and body text.

![Train tickets by priority](reports/priority_counts.png)

## Overview

The model reads a ticket's subject and body, then predicts if the ticket needs
urgent action. This repository has the Week 1 and Week 2 stages of a four-week
build: the data is explored, and two simple text models are trained and
compared on validation. Weeks 3 and 4 add a web API, a small web page, tests,
deployment, and the final test results.

## Dataset

| Item | Value |
|---|---|
| Name | IT Ticket Triage (synthetic) |
| Source | [Hugging Face — shreyabatra6/it-ticket-triage](https://huggingface.co/datasets/shreyabatra6/it-ticket-triage) |
| License | Apache-2.0 |
| Size | 3,996 tickets: train 3,218, validation 374, test 404 |
| Columns | `id`, `subject`, `body`, `category`, `priority`, `source`, `template_id` |
| Label | `priority`: Low, Medium, High, Critical |

**Note:** every ticket is synthetic, built from hand-written templates. No real
user or company data is in it. State this on your resume and in interviews.

## Label

Binary label for the first model:

- **urgent**: High or Critical
- **not urgent**: Low or Medium

Train split: 1,274 urgent vs 1,944 not urgent.

## Week 1 findings

- No missing values and no duplicate subject+body rows.
- 2,048 tickets share a subject with another ticket (templates reuse subjects),
  so the model uses subject + body as input.
- Priority counts:

| Priority | Train | Validation | Test |
|---|---:|---:|---:|
| Low | 725 | 86 | 91 |
| Medium | 1,219 | 143 | 160 |
| High | 927 | 107 | 115 |
| Critical | 347 | 38 | 38 |

- **Label-word leak:** 487 of 3,218 train tickets (15.1%) contain "priority",
  "critical", or "urgent" in the text. These words are common in urgent tickets
  (Critical 51%, High 29%, Medium 19%, Low 17%). Week 2 strips these words,
  retrains, and compares the scores.
- Full notes: [docs/week1_notes.md](docs/week1_notes.md)
- Text summary and bar chart: [reports/priority_summary.md](reports/priority_summary.md)

## Week 2 results

Two simple models were trained on the train split and compared on the
validation split (374 tickets). The test split was not used.

- Input: subject + body, lower case.
- Features: TF-IDF with one-word and two-word phrases.
- Models: Logistic Regression and Multinomial Naive Bayes.

| Features | Model | Accuracy | Precision (urgent) | Recall (urgent) | F1 (urgent) | False alarms | Missed urgent |
|---|---|---:|---:|---:|---:|---:|---:|
| Raw text | TF-IDF + Logistic Regression | 0.909 | 0.944 | 0.814 | 0.874 | 7 | 27 |
| Raw text | TF-IDF + Naive Bayes | 0.904 | 0.936 | 0.807 | 0.867 | 8 | 28 |
| Leak words removed | TF-IDF + Logistic Regression | 0.906 | 0.937 | 0.814 | 0.871 | 8 | 27 |
| Leak words removed | TF-IDF + Naive Bayes | 0.898 | 0.928 | 0.800 | 0.859 | 9 | 29 |

- **Precision (urgent):** when the model says urgent, how often it is right.
- **Recall (urgent):** how many real urgent tickets the model finds.
- **False alarms:** not-urgent tickets marked urgent.
- **Missed urgent:** urgent tickets marked not urgent.

What the results mean:

- Logistic Regression is the best model. It gets 0.909 accuracy and 0.874 F1
  for "urgent" on raw text.
- It makes 7 false alarms and misses 27 urgent tickets.
- When the leak words (`urgent`, `asap`, `priority`, `critical`) are removed,
  F1 drops from 0.874 to 0.871. The drop is small, so the model does not only
  rely on the keywords.
- The validation split is small (374 tickets), so small differences are noisy.
- Week 3 will use Logistic Regression with the leak words removed.
- Full report: [reports/week2_results.md](reports/week2_results.md)
- Week 2 notes: [docs/week2_notes.md](docs/week2_notes.md)

## Project structure

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── raw/                    # downloaded parquet files (not in git)
├── src/
│   ├── download_data.py        # downloads the dataset
│   ├── explore.py              # prints data summary, saves chart and text report
│   └── train_models.py         # trains and compares the Week 2 models
├── reports/
│   ├── priority_counts.png     # train priority counts chart
│   ├── priority_summary.md     # text chart and week 1 numbers
│   └── week2_results.md        # Week 2 model comparison table and notes
└── docs/
    ├── week1_notes.md          # questions, label choice, leak check
    └── week2_notes.md          # Week 2 answers and choice for Week 3
```

## Getting started

```bash
git clone https://github.com/Flazeglaze/it-ticket-priority-classifier.git
cd it-ticket-priority-classifier
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/download_data.py
python src/explore.py
python src/train_models.py
```

`explore.py` prints the data summary and saves both files in `reports/`.
`train_models.py` prints the Week 2 scores and saves `reports/week2_results.md`.

## Plan (Weeks 1–4)

| Week | Task | Status |
|---|---|---|
| 1 | Explore data, pick label, log findings | Done |
| 2 | Train two simple models, compare on validation | Done |
| 3 | Build the web API and a small web page | Next |
| 4 | Add tests, deploy, write results | Planned |

## Final results (Week 4)

Filled in after Week 4, using the test split once.

| Metric | Value |
|---|---|
| Test accuracy | TBD |
| Test F1 (urgent) | TBD |
| Live link | TBD |

## Resume line

Update the numbers after Week 4.

> IT Ticket Priority Classifier — Python, scikit-learn, FastAPI — trained a model
> on 3,900+ IT helpdesk tickets to flag urgent tickets; reached XX% accuracy on
> held-out test data; served the model as a web API.
