# Technical Presentation — Booking Cancellation Prediction
### End-to-end ML lifecycle on the Hotel Booking Demand dataset, framed for North Cal Courts
*Audience: technical peers · 14 slides*

---

## Slide 1 — Title & problem framing
Binary classification: P(cancel | booking features at creation time).
Business context: pre-launch pickleball facility; ₱800/booked-hour economics; targeted-friction policy.

## Slide 2 — Dataset
- Antonio, de Almeida & Nunes (2019), *Data in Brief* — 119,390 reservations, 2 Portuguese hotels, 2015–2017
- 32 columns → data dictionary with court-booking analog per variable (NB 01)
- Target `is_canceled`: 37% positive raw → ~44% after deduplication

## Slide 3 — Leakage controls (before anything else)
- `reservation_status` (= target), `reservation_status_date`, `assigned_room_type` dropped up front
- ~32k exact duplicates removed **before** the split (identical bookings must not straddle train/test)
- `country` frequency encoding fitted on train split only

## Slide 4 — Cleaning decisions
- `agent`/`company` NA → binary flags (missing = direct booking, not missing-at-random)
- Zero-guest rows, negative ADR, ADR=5400 outlier dropped; `Undefined` levels mapped
- Every decision traced to a NB 01 finding

## Slide 5 — EDA highlights
- Lead time: dominant monotone risk driver (`reports/figures/eda_overview.png`)
- Engagement features (special requests, changes, parking) negatively correlated with cancellation
- `Non Refund` ≈ 99% cancel — dataset artifact (bulk speculative bookings), flagged for limitations
- Seasonality real but secondary

## Slide 6 — Feature engineering
- `total_guests`, `total_nights`, `is_family`, `is_weekend_stay`
- `cancel_history_ratio` = prev cancels / (prev bookings + 1)
- Cyclical month encoding (sin/cos); lead-time bins for communication
- One-hot (7 categoricals) + frequency encoding (`country`, 178 levels)

## Slide 7 — Feature selection & PCA
- Embedded: RF importances — top: lead_time, country_freq, adr, deposit_type, special_requests
- No suspiciously dominant feature → supports leakage removal
- PCA: ~9/13 numeric components for 90% variance → low redundancy → keep interpretable features

## Slide 8 — Modeling protocol
- Stratified 80/20 split, seed 42, persisted to parquet (all notebooks share identical folds)
- 5-fold stratified CV on train; RandomizedSearchCV (3-fold) for RF & XGBoost
- Imbalance: class weights vs SMOTE-in-pipeline compared — equivalent → class weights chosen

## Slide 9 — Results
| Model | ROC-AUC | PR-AUC | Recall | F1 | train-test AUC gap |
|---|---|---|---|---|---|
| Logistic Regression | 0.823 | 0.653 | 0.767 | 0.608 | −0.000 |
| Random Forest | 0.899 | 0.774 | 0.762 | 0.708 | +0.079 |
| **XGBoost** | **0.904** | **0.783** | **0.827** | **0.711** | **+0.048** |

## Slide 10 — Model selection reasoning
- XGBoost: best held-out discrimination; modest train-test gap (regularization working); sharp probability scores for threshold policy; native SHAP integration
- LR kept as auditable baseline (concedes ~8 AUC points: 0.823 vs 0.904)

## Slide 11 — Business threshold optimization
- Confusion matrix → ₱: TP saves 0.4×800, FP costs 0.1×800, scaled to 441 bookings/month
- Optimal threshold 0.35 (not 0.5!) → net **₱28,200/month** protected at 35% utilization (vs ₱27,300 at naive 0.5)
- Assumption constants explicit in `src/business_value.py`, replaced by measured values post-launch

## Slide 12 — Explainability
- Global: SHAP summary — lead time, deposit type, engagement, history
- Local: per-booking waterfall = front-desk explanation view
- PDP for lead_time, special_requests, cancel_history_ratio

## Slide 13 — Fairness audit & mitigation
- Sensitive attribute: nationality (top-5 + OTHER); secondary: family status (DPD 0.087)
- Original model: DPD **0.221**, EOD **0.149**, disparate impact **0.601** → fails four-fifths rule
- Mitigation A (drop `country_freq`): AUC −5 pts **and EOD worsens to 0.256** — proxy shift; fairness-through-unawareness fails
- Mitigation B (ThresholdOptimizer, eq. odds): EOD **0.055**, F1 −0.01 — but requires explicit per-group thresholds (disparate treatment)
- **Takeaway: the audit surfaces a human policy decision, not a hyperparameter** — production model: exclude protected attributes from day one *and* keep auditing

## Slide 14 — Limitations & future work
- Domain transfer (hotels → courts): directions transfer, calibration won't — retrain on first-party data
- Time-based split as robustness follow-up; calibration curve; drift monitoring
- Deployment: advisory mode first, override logging, quarterly fairness re-audit on real sensitive axes
