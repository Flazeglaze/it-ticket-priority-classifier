# IT Ticket Priority Classifier

Predict whether an IT helpdesk ticket is urgent from its subject and body text.

![Train tickets by priority](reports/priority_counts.png)

## Overview

The model reads a ticket's subject and body, then predicts if the ticket needs
urgent action. This repository is the Week 1 stage of a four-week build: the
data is explored and the findings are written down. Weeks 2–4 add the model, a
web API, a small web page, and the final results.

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
  (Critical 51%, High 29%, Medium 19%, Low 17%). Plan: strip these words,
  retrain, and compare scores in Week 2–3.
- Full notes: [docs/week1_notes.md](docs/week1_notes.md)
- Text summary and bar chart: [reports/priority_summary.md](reports/priority_summary.md)

## Project structure

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── raw/                  # downloaded parquet files (not in git)
├── src/
│   ├── download_data.py      # downloads the dataset
│   └── explore.py            # prints data summary, saves chart and text report
├── reports/
│   ├── priority_counts.png   # train priority counts chart
│   └── priority_summary.md   # text chart and week 1 numbers
└── docs/
    └── week1_notes.md        # questions, label choice, leak check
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
```

`explore.py` prints the data summary and saves both files in `reports/`.

## Plan (Weeks 1–4)

| Week | Task | Status |
|---|---|---|
| 1 | Explore data, pick label, log findings | Done |
| 2 | Train two simple models, compare on validation | Next |
| 3 | Build the web API and a small web page | Planned |
| 4 | Add tests, deploy, write results | Planned |

## Results

Filled in after Week 4.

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
