import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ============================================================
# ONLY LOAD 5G-NIDD
# ============================================================

print("Loading ONLY 5G-NIDD Encoded.csv...")

df = pd.read_csv("Encoded.csv", low_memory=False)

print("Dataset shape:", df.shape)

# ------------------------------------------------------------
# Binary target
# ------------------------------------------------------------

y = df["Label"].map({
    "Benign": 0,
    "Malicious": 1
})

# ------------------------------------------------------------
# Top 10 features from our reproduced feature-selection step
# ------------------------------------------------------------

features = [
    "Seq",
    "Offset",
    "sTtl",
    "Proto_tcp",
    "AckDat",
    "Proto_udp",
    "State_RST",
    "State_INT",
    "TcpRtt",
    "Proto_icmp"
]

X = df[features].copy()

# Save training medians so we can use the SAME values later
medians = X.median()

X = X.fillna(medians)

# ------------------------------------------------------------
# 70/30 split used in our reproduction
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=0
)

print("Training rows:", len(X_train))
print("Testing rows :", len(X_test))

# ------------------------------------------------------------
# Train Random Forest
# ------------------------------------------------------------

rf = RandomForestClassifier(
    random_state=0,
    n_jobs=-1
)

print("\nTraining Random Forest...")

rf.fit(X_train, y_train)

# ------------------------------------------------------------
# Validate ONLY on held-out 5G-NIDD data
# ------------------------------------------------------------

pred = rf.predict(X_test)

print("\n5G-NIDD TEST RESULTS")
print("---------------------")
print("Accuracy :", accuracy_score(y_test, pred))
print("Precision:", precision_score(y_test, pred))
print("Recall   :", recall_score(y_test, pred))
print("F1       :", f1_score(y_test, pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, pred))

# ------------------------------------------------------------
# SAVE EVERYTHING NEEDED FOR FUTURE TESTING
# ------------------------------------------------------------

joblib.dump(
    rf,
    "5gnidd_rf_model.joblib"
)

joblib.dump(
    features,
    "5gnidd_features.joblib"
)

joblib.dump(
    medians,
    "5gnidd_training_medians.joblib"
)

print("\nSaved:")
print("  5gnidd_rf_model.joblib")
print("  5gnidd_features.joblib")
print("  5gnidd_training_medians.joblib")

print("\nIMPORTANT:")
print("This model was trained ONLY on Encoded.csv (5G-NIDD).")
