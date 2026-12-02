import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

df = pd.read_csv("Encoded.csv", low_memory=False)

y = df["Label"].map({
    "Benign": 0,
    "Malicious": 1
})

# Same feature family, but REMOVE Seq and Offset
features = [
    "sTtl",
    "Proto_tcp",
    "AckDat",
    "Proto_udp",
    "State_RST",
    "State_INT",
    "TcpRtt",
    "Proto_icmp",
    "State_ECO",
    "sMeanPktSz"
]

X = df[features].copy()

medians = X.median()
X = X.fillna(medians)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=0
)

rf = RandomForestClassifier(
    random_state=0,
    n_jobs=-1
)

rf.fit(X_train, y_train)

pred = rf.predict(X_test)

print("Accuracy :", accuracy_score(y_test, pred))
print("Precision:", precision_score(y_test, pred))
print("Recall   :", recall_score(y_test, pred))
print("F1       :", f1_score(y_test, pred))

joblib.dump(rf, "5gnidd_rf_no_seq_offset.joblib")
joblib.dump(features, "5gnidd_features_no_seq_offset.joblib")
joblib.dump(medians, "5gnidd_medians_no_seq_offset.joblib")

print("\nSaved leakage-reduced model.")
