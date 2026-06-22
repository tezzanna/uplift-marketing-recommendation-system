# -*- coding: utf-8 -*-
"""Utility functions for the Streamlit uplift app.

The saved models are S-Learner pipelines trained with the following features:
recency_log, history_log, zip_code, channel, is_referral, used_discount,
used_bogo and treatment flag `treat`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RAW_REQUIRED_COLUMNS = [
    "recency",
    "history",
    "used_discount",
    "used_bogo",
    "zip_code",
    "is_referral",
    "channel",
]

MODEL_COLUMNS = [
    "recency_log",
    "history_log",
    "zip_code",
    "channel",
    "is_referral",
    "used_discount",
    "used_bogo",
    "treat",
]


def prepare_client_data(client_data: pd.DataFrame, treat: int = 0, *_, **__) -> pd.DataFrame:
    """Prepare a raw client row for the saved S-Learner pipelines."""
    X = client_data.copy()

    for col in RAW_REQUIRED_COLUMNS:
        if col not in X.columns:
            raise ValueError(f"Missing required column: {col}")

    X["history_log"] = np.log1p(X["history"].astype(float))
    X["recency_log"] = np.log1p(X["recency"].astype(float))
    X["treat"] = int(treat)

    X["is_referral"] = X["is_referral"].astype(int)
    X["used_discount"] = X["used_discount"].astype(int)
    X["used_bogo"] = X["used_bogo"].astype(int)

    return X[MODEL_COLUMNS]


def predict_uplift_s_learner(
    client_data: pd.DataFrame,
    discount_model,
    bogo_model,
    num_cols=None,
    cat_cols=None,
) -> dict:
    """Predict uplift for Discount and BOGO offers using two S-Learner models."""
    X_t1 = prepare_client_data(client_data, treat=1)
    X_t0 = prepare_client_data(client_data, treat=0)

    p_discount_t1 = discount_model.predict_proba(X_t1)[:, 1]
    p_discount_t0 = discount_model.predict_proba(X_t0)[:, 1]
    p_bogo_t1 = bogo_model.predict_proba(X_t1)[:, 1]
    p_bogo_t0 = bogo_model.predict_proba(X_t0)[:, 1]

    return {
        "uplift_discount": float(p_discount_t1[0] - p_discount_t0[0]),
        "uplift_bogo": float(p_bogo_t1[0] - p_bogo_t0[0]),
        "p_discount_t1": float(p_discount_t1[0]),
        "p_discount_t0": float(p_discount_t0[0]),
        "p_bogo_t1": float(p_bogo_t1[0]),
        "p_bogo_t0": float(p_bogo_t0[0]),
    }


def get_recommendation(uplift_results: dict, threshold: float = 0.01) -> dict:
    """Convert uplift scores into a marketing action recommendation."""
    uplift_discount = uplift_results["uplift_discount"]
    uplift_bogo = uplift_results["uplift_bogo"]
    max_uplift = max(uplift_discount, uplift_bogo)

    if max_uplift > threshold:
        if uplift_discount > uplift_bogo:
            best_offer = "Discount"
            best_uplift = uplift_discount
        else:
            best_offer = "BOGO"
            best_uplift = uplift_bogo
    else:
        best_offer = "No Offer"
        best_uplift = 0.0

    if max(uplift_results.get("p_discount_t1", 0), uplift_results.get("p_bogo_t1", 0)) > 0.2:
        recommended_channel = "Multichannel"
    elif max(uplift_results.get("p_discount_t1", 0), uplift_results.get("p_bogo_t1", 0)) > 0.15:
        recommended_channel = "Web"
    else:
        recommended_channel = "Phone"

    return {
        "best_offer": best_offer,
        "best_uplift": best_uplift,
        "recommended_channel": recommended_channel,
        "uplift_discount": uplift_discount,
        "uplift_bogo": uplift_bogo,
    }


def validate_client_data(client_data: pd.DataFrame) -> tuple[bool, str]:
    """Validate a single client row before inference."""
    missing_columns = [col for col in RAW_REQUIRED_COLUMNS if col not in client_data.columns]
    if missing_columns:
        return False, f"Missing columns: {missing_columns}"

    if client_data["recency"].iloc[0] < 1 or client_data["recency"].iloc[0] > 12:
        return False, "recency must be in the range 1..12"
    if client_data["history"].iloc[0] < 0:
        return False, "history cannot be negative"
    if client_data["zip_code"].iloc[0] not in ["Surburban", "Urban", "Rural"]:
        return False, "zip_code must be Surburban, Urban or Rural"
    if client_data["channel"].iloc[0] not in ["Phone", "Web", "Multichannel"]:
        return False, "channel must be Phone, Web or Multichannel"

    return True, "Data is valid"
