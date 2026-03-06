import pandas as pd
import numpy as np
import random
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime, timedelta
from collections import Counter
import math

RAW_LOG_PATH = "data/predicted_roles_misuse.log"
CSV_PATH = "data/predicted_roles_misuse.csv"

# schema produced by training pipeline
TRAIN_FEATURE_SCHEMA = "data/training_feature_schema.csv"

np.random.seed(42)
random.seed(42)

RESOURCE_SENSITIVITY = {
    "secrets": 1.0,
    "nodes": 0.95,
    "clusterroles": 0.95,
    "configmaps": 0.6,
    "deployments": 0.5,
    "pods": 0.4,
    "services": 0.3
}

PRIVILEGED_ROLES = [
    "cluster-admin",
    "security-admin",
    "platform-admin"
]


# --------------------------------------------------------------
# Generate Synthetic Audit Logs
# --------------------------------------------------------------

def generate_raw_logs():

    roles = [
        "cluster-admin","developer","viewer","devops","security-admin",
        "qa-engineer","platform-admin","data-scientist","ops-admin","monitoring"
    ]

    users = ["alice","bob","carlos","david","eva","frank","gina","henry"]

    verbs = ["get","list","watch","create","delete","patch","update"]

    resources = [
        "pods","secrets","deployments","configmaps",
        "services","nodes","clusterroles"
    ]

    namespaces = [
        "default","payments","analytics",
        "kube-system","dev","prod"
    ]

    start = datetime.now()
    lines = []

    for i in range(500):

        role = random.choice(roles)
        user = random.choice(users)

        verb = random.choice(verbs)
        resource = random.choice(resources)
        namespace = random.choice(namespaces)

        response = random.choice([200,200,200,403,401])

        timestamp = start + timedelta(seconds=i)

        if role in PRIVILEGED_ROLES:
            verb = random.choice(["delete","create","patch","update"])
            resource = random.choice(["secrets","nodes","clusterroles"])

        line = (
            f"{timestamp.isoformat()} "
            f"user={user} "
            f"role={role} "
            f"verb={verb} "
            f"resource={resource} "
            f"namespace={namespace} "
            f"response={response}"
        )

        lines.append(line)

    with open(RAW_LOG_PATH,"w") as f:
        for l in lines:
            f.write(l+"\n")


# --------------------------------------------------------------
# Parse Logs
# --------------------------------------------------------------

def parse_logs():

    records = []

    with open(RAW_LOG_PATH) as f:

        for line in f:

            parts = line.strip().split()

            ts = parts[0]

            kv = {p.split("=")[0]:p.split("=")[1] for p in parts[1:]}

            records.append({

                "timestamp": pd.to_datetime(ts),
                "user": kv["user"],
                "role_name": kv["role"],
                "verb": kv["verb"],
                "resource": kv["resource"],
                "namespace": kv["namespace"],
                "response_code": int(kv["response"])

            })

    return pd.DataFrame(records)


# --------------------------------------------------------------
# Entropy
# --------------------------------------------------------------

def entropy(values):

    counts = Counter(values)
    total = sum(counts.values())

    probs = [c/total for c in counts.values()]

    return -sum(p*math.log(p) for p in probs)


# --------------------------------------------------------------
# Temporal Burst Score
# --------------------------------------------------------------

def burst_score(timestamps):

    timestamps = np.sort(pd.to_datetime(timestamps))

    if len(timestamps) < 2:
        return 0

    diffs = np.diff(timestamps)
    diffs_seconds = diffs / np.timedelta64(1,"s")

    mean_gap = np.mean(diffs_seconds)

    return 1/(mean_gap+1)


# --------------------------------------------------------------
# Privilege Indicator
# --------------------------------------------------------------

def privilege_indicator(role,resource):

    if role in PRIVILEGED_ROLES and resource in ["secrets","nodes","clusterroles"]:
        return 1

    return 0


# --------------------------------------------------------------
# Resource Sensitivity
# --------------------------------------------------------------

def resource_score(resource):

    return RESOURCE_SENSITIVITY.get(resource,0.2)


# --------------------------------------------------------------
# Behavioral Features
# --------------------------------------------------------------

def extract_behavioral_features(df):

    role_groups = []

    for role,group in df.groupby("role_name"):

        role_groups.append({

            "role_name": role,

            "access_frequency": len(group),

            "rbac_entropy": entropy(group["verb"]),

            "temporal_burst": burst_score(group["timestamp"].values),

            "resource_sensitivity": np.mean([
                resource_score(r) for r in group["resource"]
            ]),

            "privilege_escalation_indicator": np.mean([
                privilege_indicator(role,r) for r in group["resource"]
            ]),

            "response_code": group["response_code"].mean()

        })

    return pd.DataFrame(role_groups)


# --------------------------------------------------------------
# One-Hot Encoding
# --------------------------------------------------------------

def expand_categorical_features(df_raw):

    cat_features = ["user","verb","resource","namespace","role_name"]

    encoded = pd.get_dummies(df_raw[cat_features])

    return encoded.groupby(df_raw["role_name"]).mean()


# --------------------------------------------------------------
# Normalize Numeric Columns
# --------------------------------------------------------------

def normalize(df):

    scaler = MinMaxScaler()

    numeric_cols = df.select_dtypes(include=[np.number]).columns

    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

    return df


# --------------------------------------------------------------
# Align to Training Schema (FAST VERSION)
# --------------------------------------------------------------

def align_to_training_schema(df):

    schema = pd.read_csv(TRAIN_FEATURE_SCHEMA)

    # schema may be saved either as header columns or feature list
    if schema.shape[1] == 1:
        columns = schema.iloc[:,0].tolist()
    else:
        columns = list(schema.columns)

    # determine missing columns
    missing_cols = [c for c in columns if c not in df.columns]

    # create them all at once (no fragmentation)
    if missing_cols:
        missing_df = pd.DataFrame(
            0,
            index=df.index,
            columns=missing_cols
        )

        df = pd.concat([df, missing_df], axis=1)

    # reorder to match training schema
    df = df[columns]

    # defragment dataframe (important for large feature sets)
    df = df.copy()

    return df

# --------------------------------------------------------------
# Main Pipeline
# --------------------------------------------------------------

def predictMisuse():

    generate_raw_logs()

    df_raw = parse_logs()

    behavioral = extract_behavioral_features(df_raw)

    categorical = expand_categorical_features(df_raw)

    behavioral = behavioral.set_index("role_name")

    df_features = behavioral.join(categorical, how="left").fillna(0)

    print("Raw logs:", df_raw.shape)
    print("Behavioral features:", behavioral.shape)
    print("Categorical features:", categorical.shape)
    print("Joined features:", df_features.shape)

    df_features = normalize(df_features)

    df_features = align_to_training_schema(df_features)

    print("Generated prediction dataset shape:", df_features.shape)

    df_features.reset_index().to_csv(CSV_PATH,index=False)

    return df_features