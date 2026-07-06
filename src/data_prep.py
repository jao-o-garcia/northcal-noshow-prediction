"""Data cleaning and feature engineering for the booking cancellation pipeline.

Mirrors notebook 02 so the identical transformations can run in production
(North Cal Courts booking system) on first-party data after launch.
"""

import numpy as np
import pandas as pd

LEAKAGE_COLS = ["reservation_status", "reservation_status_date", "assigned_room_type"]

MONTH_NUM = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"], start=1)}

ONEHOT_COLS = ["hotel", "meal", "market_segment", "distribution_channel",
               "reserved_room_type", "deposit_type", "customer_type"]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Cleaning steps justified in notebook 01: leakage removal, missing values,
    undefined categories, impossible rows, exact duplicates."""
    df = df.drop(columns=[c for c in LEAKAGE_COLS if c in df.columns])

    df["children"] = df["children"].fillna(0)
    df["country"] = df["country"].fillna("UNK")
    df["has_agent"] = df["agent"].notna().astype(int)
    df["has_company"] = df["company"].notna().astype(int)
    df = df.drop(columns=["agent", "company"])

    df["meal"] = df["meal"].replace("Undefined", "SC")
    df["market_segment"] = df["market_segment"].replace("Undefined", "Online TA")
    df["distribution_channel"] = df["distribution_channel"].replace("Undefined", "TA/TO")

    df = df[(df["adults"] + df["children"] + df["babies"]) > 0]
    df = df[(df["adr"] >= 0) & (df["adr"] <= 1000)]
    return df.drop_duplicates()


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Domain features with direct court-booking analogs (see notebook 02)."""
    df = df.copy()
    df["arrival_month_num"] = df["arrival_date_month"].map(MONTH_NUM)
    df["arrival_month_sin"] = np.sin(2 * np.pi * df["arrival_month_num"] / 12)
    df["arrival_month_cos"] = np.cos(2 * np.pi * df["arrival_month_num"] / 12)

    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["is_family"] = ((df["children"] + df["babies"]) > 0).astype(int)
    df["is_weekend_stay"] = (df["stays_in_weekend_nights"] > 0).astype(int)
    df["cancel_history_ratio"] = df["previous_cancellations"] / (
        df["previous_cancellations"] + df["previous_bookings_not_canceled"] + 1)
    return df.drop(columns=["arrival_date_month"])


def encode(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode low-cardinality categoricals. `country` stays as metadata;
    frequency-encode it on the training split only (see notebook 02)."""
    return pd.get_dummies(df, columns=ONEHOT_COLS, drop_first=True, dtype=int)
