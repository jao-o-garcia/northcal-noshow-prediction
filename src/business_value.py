"""Translate classifier decisions into North Cal Courts economics.

Assumption constants come from the facility's planning model (₱800 combined
revenue per booked court-hour). Replace with measured values once the booking
system produces real save/resale/friction rates.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

HOUR_VALUE = 800            # PHP per booked court-hour (court 600 + entrance ~200)
MONTHLY_BOOKINGS = 441      # bookings/month at the 35% utilization target
SAVE_RATE = 0.40            # share of flagged would-be cancels the intervention rescues
RESALE_RATE = 0.30          # share of missed cancels that resell organically anyway
FRICTION_COST = 0.10 * HOUR_VALUE  # expected cost of asking a good customer to prepay


def value_curve(y_true, proba, thresholds=None,
                monthly_bookings=MONTHLY_BOOKINGS) -> pd.DataFrame:
    """Net protected revenue (PHP/month) at each decision threshold."""
    if thresholds is None:
        thresholds = np.arange(0.05, 0.95, 0.01)
    scale = monthly_bookings / len(y_true)
    rows = []
    for thr in thresholds:
        pred = (proba >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
        net = (tp * SAVE_RATE * HOUR_VALUE - fp * FRICTION_COST) * scale
        rows.append({"threshold": thr, "net_php_month": net,
                     "flagged_share": pred.mean()})
    return pd.DataFrame(rows)


def optimal_threshold(y_true, proba, **kwargs) -> dict:
    curve = value_curve(y_true, proba, **kwargs)
    best = curve.loc[curve["net_php_month"].idxmax()]
    return {"threshold": round(float(best["threshold"]), 2),
            "net_php_month": float(best["net_php_month"]),
            "flagged_share": float(best["flagged_share"])}
