#2️⃣ RBAC Feature Engineering
import torch

def normalize_features(X):

    mean = X.mean(dim=0)
    std  = X.std(dim=0) + 1e-8

    X_norm = (X - mean) / std

    return X_norm, mean, std


def prepare_features(X):

    X_norm, mean, std = normalize_features(X)

    return X_norm