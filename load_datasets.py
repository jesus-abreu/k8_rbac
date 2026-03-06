# 1️⃣ Kubernetes Audit Logs
import json
import random
import numpy as np
import torch
import pandas as pd
import os
import joblib

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split


def loadDatasets():

    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    DATA_FILE = "data/raw-audit-logs.log"

    os.makedirs("data", exist_ok=True)

    rows = []

    # ------------------------------------------------
    # Parse Kubernetes audit logs
    # ------------------------------------------------
    with open(DATA_FILE, "r") as f:

        for line in f:

            try:

                log = json.loads(line)

                row = {}

                row["user"] = log.get("user", {}).get("username", "unknown")
                row["verb"] = log.get("verb", "unknown")

                obj = log.get("objectRef", {})

                row["resource"] = obj.get("resource", "unknown")
                row["namespace"] = obj.get("namespace", "cluster")
                row["subresource"] = obj.get("subresource", "none")

                row["response_code"] = log.get(
                    "responseStatus", {}
                ).get("code", 0)

                row["stage"] = log.get("stage", "unknown")
                row["userAgent"] = log.get("userAgent", "unknown")

                rows.append(row)

            except:
                continue

    df = pd.DataFrame(rows)

    print("\nParsed audit log events:", len(df))

    # ------------------------------------------------
    # One-hot encode categorical variables
    # ------------------------------------------------
    categorical_cols = [
        "user",
        "verb",
        "resource",
        "namespace",
        "subresource",
        "stage",
        "userAgent"
    ]

    df_encoded = pd.get_dummies(df, columns=categorical_cols)

    feature_names = df_encoded.columns.tolist()

    # ------------------------------------------------
    # SAVE FEATURE SCHEMA (CRITICAL FOR INFERENCE)
    # ------------------------------------------------
    schema_path = "data/training_feature_schema.csv"

    pd.Series(feature_names).to_csv(schema_path, index=False)

    print("Saved training feature schema →", schema_path)

    # ------------------------------------------------
    # Normalize features
    # ------------------------------------------------
    scaler = MinMaxScaler()

    X = scaler.fit_transform(df_encoded.values)

    # SAVE SCALER FOR INFERENCE
    scaler_path = "data/feature_scaler.pkl"
    joblib.dump(scaler, scaler_path)

    print("Saved feature scaler →", scaler_path)

    y = np.zeros(len(X))

    # ------------------------------------------------
    # Train/Test split
    # ------------------------------------------------
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=SEED,
        shuffle=True
    )

    # ------------------------------------------------
    # Validation split
    # ------------------------------------------------
    val_ratio = 0.1 / 0.9

    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval,
        y_trainval,
        test_size=val_ratio,
        random_state=SEED,
        shuffle=True
    )

    # ------------------------------------------------
    # Convert to tensors
    # ------------------------------------------------
    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_val = torch.tensor(X_val, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)

    y_train = torch.tensor(y_train)
    y_val = torch.tensor(y_val)
    y_test = torch.tensor(y_test)

    # ------------------------------------------------
    # Full dataset tensor
    # ------------------------------------------------
    X_all = torch.tensor(X, dtype=torch.float32)

    # ------------------------------------------------
    # Diagnostics
    # ------------------------------------------------
    print("\nDataset sizes:")
    print("Full dataset:", X_all.shape)
    print("Train:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Test:", X_test.shape)
    print("Number of features:", len(feature_names))

    # ------------------------------------------------
    # Return datasets
    # ------------------------------------------------
    return (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        X_all,
        feature_names
    )