# Support Triage Agent — Code

## Overview

A terminal-based, corpus-grounded support triage agent for the HackerRank Orchestrate hackathon.

### Architecture

```
main.py          — CLI entry point, orchestrates the pipeline
corpus.py        — Walks data/ and loads all Markdown documents
retriever.py     — TF-IDF (scikit-learn) retrieval with cosine similarity
classifier.py    — Rule-based intent, product-area, and request-type classification
escalation.py    — Escalation decision logic (keywords + confidence threshold)
responder.py     — Grounded response synthesis from retrieved document sections
```

### Pipeline per ticket

1. **Company detection** — declared `company` field, with keyword inference fallback
2. **Request type** — keyword rules → `product_issue / feature_request / bug / invalid`
3. **Retrieval** — company-scoped TF-IDF search (top-5), global fallback if weak
4. **Product area** — keyword rules over issue+subject, doc-category fallback
5. **Escalation** — hard triggers (fraud, identity theft, prompt injection, low confidence)
6. **Response** — relevant paragraphs extracted from top retrieved docs; no hallucination
7. **Justification** — concise explanation with retrieval score + source

## Requirements

- Python 3.8+
- scikit-learn
- pandas (optional, only for exploratory use)
- numpy

## Setup

```bash
# From repo root
pip install scikit-learn numpy

# Or use the requirements file:
pip install -r code/requirements.txt
```

## Run

```bash
# From repo root:
python code/main.py

# With verbose output:
python code/main.py --verbose

# Custom paths:
python code/main.py \
  --data ./data \
  --tickets ./support_tickets/support_tickets.csv \
  --output ./support_tickets/output.csv
```

Output is written to `support_tickets/output.csv`.

## Design decisions

- **Pure TF-IDF, no LLM**: Fully deterministic, zero external API calls, fast.
- **Company-scoped retrieval**: Each company's docs are indexed separately; falls back to global index when company-specific score is weak.
- **Hard escalation triggers**: Fraud, identity theft, account access, billing disputes, prompt injection → always escalated regardless of retrieval score.
- **Low-confidence escalation**: Best cosine similarity < 0.10 → escalated rather than hallucinating.
- **Grounded responses**: Only paragraphs from retrieved documents are used; no model knowledge.

## Secrets

Read from environment variables only. Copy `.env.example` → `.env` if needed.
Never hardcode API keys.
