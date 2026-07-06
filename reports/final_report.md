# Booking No-Show & Cancellation Prediction for a Court Rental Facility

**AIM Post Graduate Diploma in AI/ML — Capstone Final Report**
Jose Jaime Garcia · July 2026

---

## 1. Problem Understanding & Framing

### 1.1 Business problem

North Cal Courts is a pickleball court rental facility opening in Congress Village, Brgy 173, North Caloocan, Metro Manila in late 2026. Its unit economics revolve around booked court-hours: each booked hour yields roughly **₱800 in combined court and entrance revenue**, and the facility breaks even at approximately **8–9 one-hour bookings per day**.

A reserved court-hour that is cancelled late or no-shows is, in most cases, **unsellable inventory** — the hour passes whether or not anyone plays. The blunt countermeasure (mandatory prepayment for all customers) works but taxes every customer with friction in a price-sensitive, community-driven market.

### 1.2 Data science framing

**Task:** binary classification — estimate P(cancellation) for each booking *at creation time*, using only information available at that moment.

**Decision supported:** a targeted-friction policy. Bookings above a risk threshold require a deposit and enter a reminder sequence; slots for very-high-risk bookings are released to a waitlist if unconfirmed. Low-risk bookings stay frictionless.

**Technical success metrics:** ROC-AUC (primary), PR-AUC, recall and F1 on the cancellation class — chosen because the dataset is imbalanced and the business cares most about *ranking* bookings by risk (the operating threshold is set by economics, not by a fixed 0.5 cutoff).

**Business KPI:** net protected revenue per month = (rescued at-risk hours × ₱800 × save-rate) − (false-alarm friction cost), evaluated at the facility's 35%-utilization planning scenario (~441 bookings/month).

### 1.3 Why train on hotel data

North Cal Courts is pre-launch: no first-party booking data exists. The **Hotel Booking Demand dataset** (Antonio, de Almeida & Nunes, 2019 — 119,390 real reservations from two Portuguese hotels, 2015–2017) is the closest available public, real-world dataset of the same behavior: *a customer reserves a paid time slot in advance and either honors or abandons it*. Lead time, deposit type, customer history, party size and seasonality all have direct court-booking analogs. The deliverable to the business is the **pipeline**: after launch, the identical preprocessing → training → evaluation → audit workflow retrains on first-party data.

## 2. Data Collection & Understanding

See notebook `01_problem_framing_and_data_understanding.ipynb` for the full data dictionary (32 variables, each with type, unit, allowed values, and its court-booking analog).

Key findings:

- **Target balance:** 37% cancelled raw; **~44% after deduplication** (the raw file contains ~32k exact duplicate rows, mostly honored city-hotel bookings).
- **Missingness is informative, not random:** `company` (94%) and `agent` (14%) missing means *no company/agent involved* — converted to binary flags rather than imputed.
- **Leakage identified up front:** `reservation_status` (contains the target verbatim), `reservation_status_date`, and `assigned_room_type` (set at check-in) — all dropped before any modeling.
- **Data errors:** 1 negative-ADR row, 1 ADR=5400 outlier, ~180 zero-guest bookings — dropped.

## 3. Preprocessing, EDA & Feature Engineering

Full detail in notebook `02_preprocessing_eda_feature_engineering.ipynb`; reusable implementation in `src/data_prep.py`.

**Cleaning:** leakage columns dropped; informative-missingness flags; `Undefined` category levels mapped; impossible rows removed; exact duplicates removed **before** the train/test split so the same booking cannot straddle it.

**EDA highlights** (figures in `reports/figures/`):

- **Lead time is the dominant risk driver** — 90+ day bookings cancel several times more often than same-week bookings.
- **Engagement predicts showing up:** special requests, booking changes and parking requirements all correlate *negatively* with cancellation.
- **The `Non Refund` artifact:** non-refundable bookings cancel at ~99% in this dataset — a known quirk driven by bulk speculative reservations. Treated as segment behavior, never causally.

**Feature engineering:** `total_guests`, `total_nights`, `is_family`, `is_weekend_stay`, `cancel_history_ratio`, cyclical month encoding, lead-time bins. One-hot encoding for 7 low-cardinality categoricals; frequency encoding for `country` (fitted on train only). The raw `country` code is carried as **audit metadata, not a model feature**.

**Feature selection (embedded):** Random Forest importances confirm lead time, rate, deposit type and engagement dominate, with no suspiciously perfect feature (a leakage tell). **PCA:** ~9 of 13 scaled numeric components needed for 90% variance → the numeric space is not redundant, so the final model keeps original, interpretable features (the operator acts on named features).

## 4. Model Implementation & Evaluation

Protocol: stratified 80/20 split (seed 42) persisted to parquet; 5-fold stratified CV on train; RandomizedSearchCV for tree ensembles; imbalance handled by class weighting after a controlled comparison with SMOTE-inside-CV showed no material difference.

| Model | ROC-AUC | PR-AUC | Recall (cancel) | F1 |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.823 | 0.653 | 0.767 | 0.608 |
| Random Forest (tuned) | 0.899 | 0.774 | 0.762 | 0.708 |
| **XGBoost (tuned, selected)** | **0.904** | **0.783** | **0.827** | **0.711** |

Train-test AUC gaps: LR −0.000 (no memorization), RF +0.079, XGBoost +0.048 — the tuned XGBoost generalizes better than the Random Forest at higher test performance.

**Selection reasoning.** XGBoost wins on every held-out metric, shows a modest train-test gap (CV and test scores agree), produces sharp probability scores suited to a threshold policy, and integrates natively with SHAP for per-booking explanations. Logistic regression remains documented as the auditable fallback.

**Business threshold optimization.** Converting the confusion matrix into pesos (TP saves 0.4 × ₱800; FP costs 0.1 × ₱800; scaled to 441 bookings/month) shows the profit-optimal threshold is **0.35**, not the default 0.5, protecting **≈₱28,200/month** net at the 35% utilization scenario with **46% of bookings flagged** for prepayment. (The flagged share tracks this dataset's high ~44% cancellation base rate; at North Cal's expected lower no-show rate the same policy flags proportionally fewer customers.) Assumption constants are explicit in `src/business_value.py` and will be replaced by measured values from the booking system.

## 5. Explainability, Limitations, Bias & Fairness

**Explainability.** SHAP (TreeSHAP) global summary confirms lead time, engagement and history as risk drivers; per-booking waterfall plots provide the front-desk explanation view. PDPs show model-level behavior of the top features.

**Limitations (critical discussion).**
1. *Domain transfer:* directional patterns are behavioral and expected to transfer from hotels to courts; absolute probabilities are not. The model ships as a retrainable pipeline with monthly calibration monitoring.
2. *The Non-Refund artifact* is a caution against causal readings of observational data; policy changes will be A/B tested.
3. *Imbalance* is mild and handled; *leakage* controls documented; *overfitting* checked via train-test gap and CV-test agreement.
4. Natural robustness follow-up: time-based split (train 2015–16 / test 2017).

**Fairness audit.** The model gates a payment policy, so group-level error disparities are direct commercial and ethical harms. Audited across nationality groups (top-5 + OTHER; national origin is a protected class) and family status:

- Demographic parity difference: **0.221**
- Equalized odds difference: **0.149**
- Disparate impact ratio: **0.601** — fails the four-fifths rule (≥ 0.8), so mitigation is required, not optional

**Mitigations compared — with an honest tension.** (A) Removing the `country_freq` proxy and retraining cost ~5 AUC points (0.904 → 0.855) and *worsened* equalized odds (0.149 → 0.256): the model shifted its reliance onto correlated proxies — a live demonstration that "fairness through unawareness" fails. (B) fairlearn's `ThresholdOptimizer` under equalized odds achieved by far the best fairness (EOD 0.055, DPD 0.110) at almost no F1 cost — but per-group thresholds mean explicitly treating customers differently by nationality at decision time, which is its own form of disparate treatment.

**Recommendation:** what transfers to North Cal is the *audit*, not either mitigation verbatim. The production model trains on first-party data with protected attributes excluded from day one **and** is audited exactly as above (exclusion alone provably doesn't guarantee fairness). Deploy in advisory mode with human override; re-audit quarterly on locally relevant axes (neighborhood, payment method as socioeconomic proxy); publish objective policy criteria — lead time and no-show history, never group identity.

## 6. Conclusion

The project demonstrates the complete ML lifecycle — framing, data understanding, cleaning, EDA, feature engineering, model comparison, threshold economics, explainability and fairness auditing — on real reservation data, producing a deployable asset for a real business: a booking-risk pipeline that North Cal Courts retrains on its own data at launch, projected to protect a five-figure peso amount monthly at target utilization while concentrating friction on the small minority of genuinely risky bookings.

## References

- Antonio, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief*, 22, 41–49.
- Public data mirror: TidyTuesday 2020-02-11 (`rfordatascience/tidytuesday`).
- Fairlearn: Bird, S. et al. (2020). Fairlearn: A toolkit for assessing and improving fairness in AI.
- Lundberg, S. & Lee, S.-I. (2017). A unified approach to interpreting model predictions (SHAP). *NeurIPS*.
