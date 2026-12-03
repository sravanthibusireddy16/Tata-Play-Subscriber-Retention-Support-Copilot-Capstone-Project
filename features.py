import numpy as np
import pandas as pd


def build_subscriber_features(
    subs_df: pd.DataFrame,
    recharges_df: pd.DataFrame,
    cutoff_date: str = "2026-03-31",
) -> pd.DataFrame:
    """Build modelling features by joining 6-month recharge aggregates as of cutoff_date."""
    cutoff = pd.Timestamp(cutoff_date)
    df = subs_df.copy().replace({None: np.nan})
    rech = recharges_df.copy().replace({None: np.nan})

    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"])
    rech_valid = rech[rech["recharge_date"] <= cutoff]

    success_counts = (
        rech_valid[rech_valid["status"] == "success"]
        .groupby("subscriber_id")
        .size()
        .rename("n_success_6m")
    )
    failed_counts = (
        rech_valid[rech_valid["status"] == "failed"]
        .groupby("subscriber_id")
        .size()
        .rename("n_failed_6m")
    )
    last_success = (
        rech_valid[rech_valid["status"] == "success"]
        .groupby("subscriber_id")["recharge_date"]
        .max()
    )
    recency_days = (cutoff - last_success).dt.days.rename("recency_days")

    out = (
        df.merge(success_counts, on="subscriber_id", how="left")
        .merge(failed_counts, on="subscriber_id", how="left")
        .merge(recency_days, on="subscriber_id", how="left")
    )
    out["n_success_6m"] = out["n_success_6m"].fillna(0).astype(int)
    out["n_failed_6m"] = out["n_failed_6m"].fillna(0).astype(int)
    return out
