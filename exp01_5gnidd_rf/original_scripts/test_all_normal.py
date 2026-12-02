import glob
import os
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier


# =========================================================
# Train reproduced 5G-NIDD model
# =========================================================

print("Loading 5G-NIDD...")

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

X_train, _, y_train, _ = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=0
)

print("Training Random Forest...")

rf = RandomForestClassifier(
    random_state=0,
    n_jobs=-1
)

rf.fit(X_train, y_train)

print("Model ready.\n")


# =========================================================
# Test all benign captures
# =========================================================

results = []

csv_files = sorted(glob.glob("features_csv/*.csv"))

for csv_file in csv_files:

    capture = os.path.basename(csv_file)

    try:
        my = pd.read_csv(csv_file, low_memory=False)
    except Exception as e:
        print("FAILED:", capture, e)
        continue

    if len(my) == 0:
        print("EMPTY:", capture)
        continue

    # Create same one-hot features
    proto = (
        my["Proto"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    state = (
        my["State"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    my["Proto_tcp"] = (proto == "tcp").astype(int)
    my["Proto_udp"] = (proto == "udp").astype(int)
    my["Proto_icmp"] = (proto == "icmp").astype(int)

    my["State_RST"] = (state == "RST").astype(int)
    my["State_INT"] = (state == "INT").astype(int)

    for col in [
        "Seq",
        "Offset",
        "sTtl",
        "AckDat",
        "TcpRtt"
    ]:
        my[col] = pd.to_numeric(
            my[col],
            errors="coerce"
        )

    X_my = my[features].copy()
    X_my = X_my.fillna(0)

    pred = rf.predict(X_my)

    total = len(pred)
    benign = int((pred == 0).sum())
    malicious = int((pred == 1).sum())

    # Since every capture is known benign:
    # malicious prediction = false positive
    fpr = (malicious / total) * 100

    results.append({
        "Capture": capture,
        "Total_Flows": total,
        "Predicted_Benign": benign,
        "Predicted_Malicious": malicious,
        "False_Positive_Rate_Percent": fpr
    })

    print(
        f"{capture:40s} "
        f"Flows={total:6d}  "
        f"Benign={benign:6d}  "
        f"Malicious={malicious:6d}  "
        f"FPR={fpr:7.3f}%"
    )


# =========================================================
# Save summary
# =========================================================

results = pd.DataFrame(results)

results = results.sort_values(
    "False_Positive_Rate_Percent",
    ascending=False
)

results.to_csv(
    "normal_capture_results.csv",
    index=False
)

print("\n============================================")
print("SUMMARY")
print("============================================")

print(results.to_string(index=False))

total_flows = results["Total_Flows"].sum()
total_fp = results["Predicted_Malicious"].sum()

overall_fpr = (
    total_fp / total_flows * 100
    if total_flows > 0
    else 0
)

print("\nTotal benign flows:", total_flows)
print("Total false positives:", total_fp)
print(f"Overall false-positive rate: {overall_fpr:.4f}%")

print("\nSaved: normal_capture_results.csv")
