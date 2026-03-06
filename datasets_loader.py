# ================================================================
# 📦 datasets_loader.py
# ================================================================
# Loads and preprocesses the Operator Drift CSV datasets
# Returns ready-to-use torch.FloatTensors for:
#   X_train, X_val, X_test, X_all
# ================================================================

import re
import pandas as pd
import numpy as np
import torch


# ----------------------------------------------------------------
# 🧩 Helper: Encode version strings numerically
# ----------------------------------------------------------------
def _encode_version(v):
    """
    Convert version strings like:
    'v4.17.1', '4.17', '4.17.2', 'latest'
    into float values.

    Always returns float or np.nan.
    """
    if pd.isna(v):
        return np.nan

    # Convert to string safely
    v = str(v).strip().lower()

    if v == "latest":
        return np.nan

    # Extract major.minor (ignore patch)
    match = re.search(r'(\d+)\.(\d+)', v)
    if match:
        major = int(match.group(1))
        minor = int(match.group(2))
        return float(f"{major}.{minor}")

    return np.nan

# ----------------------------------------------------------------
# 🧩 Helper: Clean and bound numeric columns
# ----------------------------------------------------------------
def _clean_and_bound(df, num_cols):
    """Ensure all numeric features are float32, bounded in [0,1], with NaNs fixed."""
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)

        if df[col].isna().any():
            mean_val = df[col].mean() if not np.isnan(df[col].mean()) else 0.0
            df[col] = df[col].fillna(mean_val)

        df[col] = df[col].clip(0.0, 1.0)

    return df


# ----------------------------------------------------------------
# 🧩 Main function: dataSetsLoader
# ----------------------------------------------------------------
def dataSetsLoader(
    train_path="operators_drift_train_features.csv",
    val_path="operators_drift_val_features.csv",
    test_path="operators_drift_test_features.csv",
):
    """
    Load and preprocess Operator Drift datasets.

    Parameters
    ----------
    train_path, val_path, test_path : str
        Paths to CSV files (normalized to [0,1]).

    Returns
    -------
    X_train, X_val, X_test, X_all : torch.FloatTensor
        Cleaned and normalized datasets ready for the AE/K-Means pipeline.
    """

    # --- Numeric feature columns ---
    num_cols = [
        "operator_version", "desired_version", "version_drift", "replica_count",
        "cpu_request_ratio", "mem_request_ratio", "pods_ready_ratio", "cluster_load_avg",
        "upgrade_age_days", "alerts_fired", "config_change_freq", "operator_health_score",
        "crd_count", "resource_quota_usage_ratio", "operator_pod_status_bad_ratio",
        "node_count", "operator_dependency_count", "duplicate_dependency_count",
        "pending_upgrade_count", "config_override_count", "anomaly_score",
    ]

    # --- Load datasets ---
    train_df = pd.read_csv(train_path, header=None, names=num_cols)
    val_df = pd.read_csv(val_path, header=None, names=num_cols)
    test_df = pd.read_csv(test_path, header=None, names=num_cols)

    # --- Encode version strings ---
    for df in [train_df, val_df, test_df]:
        df["operator_version"] = df["operator_version"].apply(_encode_version)
        df["desired_version"] = df["desired_version"].apply(_encode_version)

    # --- Replace "latest" with max+0.01 ---
    all_versions = []
    for df in [train_df, val_df, test_df]:
        all_versions.extend(df["operator_version"].dropna().tolist())
        all_versions.extend(df["desired_version"].dropna().tolist())

    # Convert everything to numeric explicitly
    all_versions = pd.to_numeric(all_versions, errors="coerce")
    
    # Drop NaNs
    all_versions = all_versions[~np.isnan(all_versions)]
    
    if len(all_versions) == 0:
        fill_value = 1.0
    else:
        fill_value = round(float(np.max(all_versions)) + 0.01, 2)

    for df in [train_df, val_df, test_df]:
        df["operator_version"] = df["operator_version"].fillna(fill_value)
        df["desired_version"] = df["desired_version"].fillna(fill_value)

    print(f"Encoded version fields. 'latest' mapped to {fill_value}")

    # --- Clean and bound numeric columns ---
    for df in [train_df, val_df, test_df]:
        _clean_and_bound(df, num_cols)

    print("Cleaned and normalized numeric columns.")

    # --- Convert to torch tensors ---
    X_train = torch.tensor(train_df[num_cols].values, dtype=torch.float32)
    X_val = torch.tensor(val_df[num_cols].values, dtype=torch.float32)
    X_test = torch.tensor(test_df[num_cols].values, dtype=torch.float32)
    X_all = torch.cat([X_train, X_val, X_test], dim=0)
    
    print(
        f"Dataset tensors ready: "
        f"train={X_train.shape}, val={X_val.shape}, "
        f"test={X_test.shape}, all={X_all.shape}"
    )
    print("Training sample preview:\n", X_train[:3])
    print("Validation sample preview:\n", X_val[:3])
    print("Test sample preview:\n", X_test[:3])

    return X_train, X_val, X_test, X_all, num_cols
