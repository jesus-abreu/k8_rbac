#6️⃣ Risk Model
import torch

def compute_risk_probability(anomaly_scores):

    probs = torch.sigmoid(anomaly_scores)

    return probs