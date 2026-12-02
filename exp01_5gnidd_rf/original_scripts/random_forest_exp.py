import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Load encoded dataset
df = pd.read_csv("Encoded.csv", low_memory=False)

# Binary target
y = df["Label"].map({
    "Benign": 0,
    "Malicious": 1
})

# Your reproduced top-10 features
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
X = X.fillna(X.median())

# 70/30 split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=0
)

print("Train shape:", X_train.shape)
print("Test shape :", X_test.shape)

# Random Forest
rf = RandomForestClassifier(
    random_state=0,
    n_jobs=-1
)

rf.fit(X_train, y_train)

# Predict
y_pred = rf.predict(X_test)

# Results
print("\nAccuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1       :", f1_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Benign", "Malicious"],
        digits=6
    )
)