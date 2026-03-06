# ================================================================
# create_datasets.py
# ================================================================

import pandas as pd
import numpy as np
import random

random.seed(42)
np.random.seed(42)

# ----------------------------------------------------------------
# Common features for OpenShift operator state
# ----------------------------------------------------------------
FEATURE_COLS = [
    "operator_version", "desired_version", "version_drift", "replica_count",
    "cpu_request_ratio", "mem_request_ratio", "pods_ready_ratio", "cluster_load_avg",
    "upgrade_age_days", "alerts_fired", "config_change_freq",
    "crd_count", "resource_quota_usage_ratio", "operator_pod_status_bad_ratio",
    "node_count", "operator_dependency_count", "duplicate_dependency_count",
    "pending_upgrade_count", "config_override_count", "anomaly_score"
]


def make_dataset(n_samples: int):
    df = pd.DataFrame({
        "operator_version": np.random.choice([4.15, 4.16, 4.17, 4.18], n_samples),
        "desired_version": np.random.choice([4.17, 4.18, 4.19, "latest"], n_samples),
        "version_drift": np.random.rand(n_samples),
        "replica_count": np.random.randint(1, 5, n_samples),
        "cpu_request_ratio": np.random.uniform(0.2, 1.5, n_samples),
        "mem_request_ratio": np.random.uniform(0.3, 1.8, n_samples),
        "pods_ready_ratio": np.random.uniform(0.6, 1.0, n_samples),
        "cluster_load_avg": np.random.uniform(0.1, 5.0, n_samples),
        "upgrade_age_days": np.random.randint(0, 120, n_samples),
        "alerts_fired": np.random.randint(0, 50, n_samples),
        "config_change_freq": np.random.randint(0, 15, n_samples),
        "crd_count": np.random.randint(5, 80, n_samples),
        "resource_quota_usage_ratio": np.random.uniform(0.1, 1.2, n_samples),
        "operator_pod_status_bad_ratio": np.random.uniform(0.0, 0.4, n_samples),
        "node_count": np.random.randint(3, 20, n_samples),
        "operator_dependency_count": np.random.randint(1, 8, n_samples),
        "duplicate_dependency_count": np.random.randint(0, 3, n_samples),
        "pending_upgrade_count": np.random.randint(0, 2, n_samples),
        "config_override_count": np.random.randint(0, 10, n_samples),
        "anomaly_score": np.random.uniform(0, 1, n_samples),
    })

    # --- Convert 'latest' to numeric max+0.01 ---
    df["desired_version"] = df["desired_version"].replace("latest", 4.20).astype(float)
    df["operator_version"] = df["operator_version"].astype(float)

    # --- Ensure all columns are numeric ---
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    return df


# ----------------------------------------------------------------
# Generate splits
# ----------------------------------------------------------------
def generateSplits():

    splits = {"train": 300, "test": 100, "val": 50}

    for split, n in splits.items():
        features = make_dataset(n)

        # ----- CSVs (normalized 0–1 for model) -----
        norm = features.copy()

        for c in norm.columns:
            if pd.api.types.is_numeric_dtype(norm[c]):
                min_val = norm[c].min()
                max_val = norm[c].max()

                if max_val > min_val:
                    norm[c] = (norm[c] - min_val) / (max_val - min_val)
                else:
                    norm[c] = 0.0  # constant column
            else:
                norm[c] = 0.0  # safety fallback

        norm.to_csv(f"operators_drift_{split}_features.csv", index=False)

        # ----- Excel files (raw, unnormalized) -----
        features.to_excel(f"operators_drift_{split}_features.xlsx", index=False)

    print("Generated all datasets (CSV normalized + Excel raw).")
