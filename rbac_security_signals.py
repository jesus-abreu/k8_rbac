#5️⃣ RBAC Security Signals
import torch

def generate_security_signals(anomaly_scores):

    signals = {}

    signals["mean_score"] = anomaly_scores.mean().item()
    signals["max_score"]  = anomaly_scores.max().item()
    signals["min_score"]  = anomaly_scores.min().item()

    signals["std_score"]  = anomaly_scores.std().item()

    return signals