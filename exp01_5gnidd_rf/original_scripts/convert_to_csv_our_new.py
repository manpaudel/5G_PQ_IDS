import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier


# ============================================================
# PART 1 — Recreate our reproduced 5G-NIDD Random Forest
# ============================================================

df = pd.read_csv("Encoded.csv", low_memory=False)

y = df["Label"].map({
    "Benign": 0,
    "Malicious": 1
})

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

print("Training reproduced 5G-NIDD model...")
rf.fit(X_train, y_train)

print("Model trained.")


# ============================================================
# PART 2 — Load YOUR Argus features
# ============================================================

my = pd.read_csv("falcon8_features.csv", low_memory=False)

print("\nYour flows:", len(my))


# ============================================================
# PART 3 — Create same one-hot features expected by model
# ============================================================

my["Proto_tcp"] = (my["Proto"].str.strip() == "tcp").astype(int)
my["Proto_udp"] = (my["Proto"].str.strip() == "udp").astype(int)
my["Proto_icmp"] = (my["Proto"].str.strip() == "icmp").astype(int)

my["State_RST"] = (my["State"].str.strip() == "RST").astype(int)
my["State_INT"] = (my["State"].str.strip() == "INT").astype(int)


# ============================================================
# PART 4 — Select same top-10 features
# ============================================================

X_my = my[features].copy()

# Force numeric where appropriate
for col in [
    "Seq",
    "Offset",
    "sTtl",
    "AckDat",
    "TcpRtt"
]:
    X_my[col] = pd.to_numeric(
        X_my[col],
        errors="coerce"
    )

X_my = X_my.fillna(0)


# ============================================================
# PART 5 — Predict
# ============================================================

pred = rf.predict(X_my)

my["Prediction"] = pred

my["Prediction_Label"] = my["Prediction"].map({
    0: "Benign",
    1: "Malicious"
})


# ============================================================
# PART 6 — Results
# ============================================================

print("\nPrediction counts:")
print(my["Prediction_Label"].value_counts())

print("\nPrediction percentages:")
print(
    my["Prediction_Label"]
    .value_counts(normalize=True)
    .mul(100)
)

print("\nBy protocol:")
print(
    pd.crosstab(
        my["Proto"],
        my["Prediction_Label"]
    )
)

# Save detailed results
my.to_csv(
    "falcon8_predictions.csv",
    index=False
)

print("\nSaved: falcon8_predictions.csv")