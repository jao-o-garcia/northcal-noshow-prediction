# Business Presentation — North Cal Courts
### Protecting Booked Court-Hours with a No-Show Risk Model
*Audience: owners / executives · 10 slides*

---

## Slide 1 — Title
**Every empty booked court is money already lost.**
A no-show risk model for North Cal Courts — built now, deployed with the booking system at launch.

---

## Slide 2 — The problem in one number
- Each booked court-hour ≈ **₱800** revenue (court ₱600 + entrance ~₱200)
- Break-even ≈ **8–9 bookings/day** — every honored booking counts
- A cancelled or no-show slot is **unsellable inventory**: the hour passes whether or not someone plays
- Blanket fixes hurt: requiring prepayment from *everyone* adds friction that suppresses demand in a price-sensitive market

---

## Slide 3 — The idea
**Score every booking for cancellation risk the moment it's made.**
- Low risk → frictionless booking, pay on site
- High risk → require deposit / trigger reminder sequence / auto-release slot to the waitlist
- Friction goes only where the risk is — most customers never feel it

---

## Slide 4 — How we built it before having our own data
- North Cal is pre-launch → no booking history yet
- Trained the system on **119,000 real reservations** (public hotel booking dataset) — the same behavior: *reserve a paid time slot in advance, honor or abandon it*
- What transfers: the *pipeline* and the risk patterns (booking far ahead = risky; engaged customers show up)
- After launch: the identical pipeline **retrains on North Cal's own booking data**

---

## Slide 5 — What the model learned (plain language)
1. **Lead time** — bookings made months ahead cancel far more than same-week bookings
2. **Engagement** — customers who make requests or changes to their booking show up; silence is a risk signal
3. **History** — past cancellers cancel again; repeat customers are safe
4. Every risk flag comes with **its reasons** shown to staff — no black box at the front desk

---

## Slide 6 — Performance
- Correctly ranks a cancelling booking above an honored one **90% of the time** (ROC-AUC 0.904)
- At the chosen operating point: catches **83% of cancellations**
- Note: the training dataset has an unusually high 44% cancellation rate, so ~46% of its bookings get flagged; at a court facility's lower no-show rate, far fewer customers ever see a deposit request

---

## Slide 7 — What it's worth (ROI)
At the 35% utilization target (~441 bookings/month):
- Net protected revenue ≈ **₱28,200 / month** (savings from rescued bookings minus friction cost of false alarms)
- Model inference cost: ≈ ₱0 per booking (runs inside the booking system)
- Assumptions are explicit (40% of flagged cancels rescued, 10% friction churn) — **replaced by measured values from month 1 of real data**

---

## Slide 8 — Risks & how we handle them
| Risk | Mitigation |
|---|---|
| Hotel patterns ≠ court patterns | Directional patterns transfer; retrain on own data from month 1; monitor monthly |
| Unfair flagging of customer groups | Fairness audit built in — and it caught real disparities in testing. Production model excludes identity attributes **and** is re-audited quarterly (our tests show exclusion alone isn't enough) |
| Customer backlash to deposits | Human override at front desk; published objective policy (lead time, history — never identity) |
| Over-trusting the model early | Model *advises*, staff decide; every override logged as training signal |

---

## Slide 9 — Recommendations
1. Ship the risk model inside the booking system at launch (zero extra infrastructure)
2. Start in **advisory mode** (staff see flags, no automatic policy) for the first 4–6 weeks
3. Switch on targeted prepayment once real-data calibration is confirmed
4. Re-audit fairness quarterly; review threshold monthly against actual save/friction rates

---

## Slide 10 — The ask
- Approve inclusion of risk scoring in the booking system build
- Approve the deposit policy framework (objective criteria, human override, published rules)
- Nominate an owner for the monthly model review (15 min/month)
