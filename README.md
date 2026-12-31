# Project 1 — IT Ticket Priority Classifier

Predict the priority of an IT helpdesk ticket from its subject and body text.

This is week 1 of the project: understand the data and write down the questions
the model must answer.

## Dataset

- Name: IT Ticket Triage (synthetic)
- Source: https://huggingface.co/datasets/shreyabatra6/it-ticket-triage
- License: Apache-2.0
- Size: 3,996 tickets (train 3,218, validation 374, test 404)
- Columns: `id`, `subject`, `body`, `category`, `priority`, `source`, `template_id`
- Label: `priority` — one of Low, Medium, High, Critical
- Note: every ticket is synthetic (generated from templates and checked by hand).
  No real customer data is in it. Say this in your resume and in interviews.

## Goal

Train a model that reads a ticket and predicts if it is urgent.
Week 1 picks the label. For the first version, use binary labels:
`urgent = High or Critical`, `not urgent = Low or Medium`.
You can try all four classes later as a stretch goal.

## Folder layout

```
project-1-ticket-triage/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── raw/              # downloaded parquet files (not in git)
├── src/
│   ├── download_data.py  # downloads the dataset
│   └── explore.py        # week 1: prints a data summary and saves a chart
├── reports/              # priority_counts.png (chart) and priority_summary.md (text summary)
└── docs/
    └── week1_notes.md    # fill this in during week 1
```

## Setup

```bash
cd project-1-ticket-triage
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/download_data.py
python src/explore.py
```

## Week 1 tasks

1. Run `download_data.py` and `explore.py`.
2. Read the output. Fill in `docs/week1_notes.md`.
3. Write down 3 questions the model must answer.
4. Pick the label: urgent (High + Critical) vs not urgent (Low + Medium).
5. Write one sentence on the known weakness of this data (it is synthetic).

## Resume line (update the result later)

> IT Ticket Priority Classifier — Python, scikit-learn, FastAPI — trained a model
> on 3,900+ IT helpdesk tickets to flag urgent tickets; reached XX% accuracy on
> held-out test data; served the model as a web API.
