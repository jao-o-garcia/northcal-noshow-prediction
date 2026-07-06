# Booking No-Show & Cancellation Prediction for a Court Rental Facility

**AIM Post Graduate Diploma in AI/ML — Capstone Project (June 2025 cohort)**
Author: Jose Jaime Garcia

## Business Problem

North Cal Courts is a pickleball court rental facility opening in Congress Village, Brgy 173, North Caloocan (Metro Manila, Philippines) in late 2026. Its revenue model depends on **booked court-hours**: each booked hour generates roughly ₱800 in combined court and entrance revenue, and the facility breaks even at roughly 8–9 one-hour bookings per day.

In this model, **cancellations and no-shows are the single most direct revenue leak**: a court-hour that is reserved but not honored cannot be resold on short notice, and blanket countermeasures (requiring full prepayment from everyone, overbooking, strict cancellation fees) add friction that suppresses demand in a price-sensitive, community-driven market.

**The goal of this project is a machine learning model that predicts, at booking time, the probability that a reservation will be cancelled or result in a no-show** — so the operator can apply *targeted* interventions (deposit requirements, reminder sequences, waitlist release of at-risk slots) only where the risk justifies the friction.

## Why a Hotel Bookings Dataset?

North Cal Courts is pre-launch, so no first-party booking data exists yet. This project therefore trains and validates the full pipeline on the **Hotel Booking Demand** dataset — ~119,000 real reservations from two Portuguese hotels (2015–2017) with a cancellation label — because it is the best available public dataset of the same underlying behavior: *a customer reserves a paid time slot in advance, and either honors or abandons it*. Lead time, deposit type, repeat-customer history, seasonality, and group size all transfer conceptually to court bookings.

The deliverable to the business is the **pipeline itself**: once the booking system accumulates real data post-launch, the identical preprocessing, modeling, and evaluation workflow retrains on first-party data.

> Dataset citation: Antonio, N., de Almeida, A., & Nunes, L. (2019). *Hotel booking demand datasets.* Data in Brief, 22, 41–49.

## ML Task & Success Metrics

| | |
|---|---|
| **Task** | Binary classification (`is_canceled`) |
| **Technical metrics** | ROC-AUC (primary), F1 / recall on the cancellation class, precision-recall AUC (class imbalance ~37%) |
| **Business KPI** | Projected revenue protected per month = at-risk booked hours correctly flagged × ₱800 × intervention save-rate; reduction in blanket-prepayment friction |

## Repository Structure

```text
northcal-noshow-prediction/
│
├── data/
│   ├── raw/            # hotel_bookings.csv (unmodified source data)
│   └── processed/      # cleaned & feature-engineered datasets
├── models/             # trained model artifacts + configurations
├── notebooks/
│   ├── 01_problem_framing_and_data_understanding.ipynb
│   ├── 02_preprocessing_eda_feature_engineering.ipynb
│   ├── 03_model_development_and_evaluation.ipynb
│   ├── 04_explainability_bias_and_fairness_audit.ipynb
│   └── 05_technical_presentation_slides.ipynb   # source for the Jupyter Slides deck
├── src/                # reusable pipeline code
├── reports/            # EDA report, figures, final report PDF
├── presentations/
│   ├── technical_deck_jupyter_slides.html  # Jupyter/reveal.js slides — technical audience
│   ├── technical_deck.pptx                 # same content, PowerPoint format
│   └── business_deck.pptx                  # ROI-focused deck — executive audience
├── README.md
└── requirements.txt
```

## Results Summary

| Model | ROC-AUC | PR-AUC | Recall (cancel) | F1 |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.823 | 0.653 | 0.767 | 0.608 |
| Random Forest (tuned) | 0.899 | 0.774 | 0.762 | 0.708 |
| **XGBoost (tuned, selected)** | **0.904** | **0.783** | **0.827** | **0.711** |

At the profit-optimal decision threshold (0.35, chosen by converting the confusion matrix into
North Cal's peso economics), the model protects **≈₱28,200/month** net at the facility's 35%
utilization planning scenario. The fairness audit found real disparities across nationality
groups (disparate impact 0.601 — fails the four-fifths rule) and the mitigation comparison
demonstrates that dropping the sensitive proxy *worsens* equalized odds while post-processing
fixes the metrics at the cost of explicit group-based thresholds — a policy tension documented
honestly in notebook 04 and the final report.

## Setup

```bash
pip install -r requirements.txt
jupyter lab
```

Run the notebooks in order (01 → 04). Each notebook maps to the capstone rubric steps and is self-contained with reproducible seeds.

## Ethical AI Note

The dataset contains nationality (`country`) and group-composition attributes. The fairness audit (notebook 04) evaluates model performance across these groups using demographic parity and equalized odds, and discusses whether such attributes should be permitted to influence deposit policy at all — particularly relevant for a facility serving a working-class residential community, where an unaudited model could quietly price out the very customers the business depends on.
