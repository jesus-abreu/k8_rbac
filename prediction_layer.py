# 8️⃣ Prediction Layer
# ==============================================================
# RBAC MISUSE PREDICTION INTERPRETATION LAYER
#
# This module does NOT run ML models.
# It only interprets probabilities produced by the Risk Model.
# ==============================================================

import pandas as pd
import numpy as np


def prediction_layer(df, risk_probs):

    print("\nApplying prediction layer...")

    # ----------------------------------------------------------
    # Defensive copy
    # ----------------------------------------------------------

    df = df.copy()

    # ----------------------------------------------------------
    # Convert probabilities to numpy
    # (supports torch tensors, lists, numpy arrays)
    # ----------------------------------------------------------

    if hasattr(risk_probs, "detach"):      # torch tensor
        risk_probs = risk_probs.detach().cpu().numpy()

    risk_probs = np.asarray(risk_probs).flatten()

    # ----------------------------------------------------------
    # Validate dimensions
    # ----------------------------------------------------------

    if len(risk_probs) != len(df):
        raise ValueError(
            f"Prediction layer error: "
            f"{len(risk_probs)} probabilities received for {len(df)} rows"
        )

    # ----------------------------------------------------------
    # Attach probability produced by the risk model
    # ----------------------------------------------------------

    df["P(misuse)"] = risk_probs

    print("\nSample risk probabilities:")
    print(df["P(misuse)"].head().values)

    # ----------------------------------------------------------
    # Security classification
    # ----------------------------------------------------------

    def classify_probability(p):

        if p >= 0.90:
            return "CRITICAL"

        elif p >= 0.70:
            return "HIGH_RISK"

        elif p >= 0.55:
            return "SUSPICIOUS"

        else:
            return "NORMAL"

    df["misuse_label"] = df["P(misuse)"].apply(classify_probability)

    # ----------------------------------------------------------
    # Optional: ranking for dashboards
    # ----------------------------------------------------------

    df["risk_rank"] = df["P(misuse)"].rank(ascending=False, method="dense")

    # ----------------------------------------------------------
    # Role-level aggregation
    # ----------------------------------------------------------

    role_risk = (
        df.groupby("role_name")
        .agg(
            avg_probability=("P(misuse)", "mean"),
            max_probability=("P(misuse)", "max"),
            events=("role_name", "count")
        )
        .sort_values("avg_probability", ascending=False)
    )

    # ----------------------------------------------------------
    # Display results
    # ----------------------------------------------------------

    print("\nTop RBAC misuse predictions:\n")

    print(
        df[["role_name", "P(misuse)", "misuse_label", "risk_rank"]]
        .sort_values("P(misuse)", ascending=False)
    )

    print("\nRole-level risk summary:\n")

    print(role_risk)

    return df, role_risk