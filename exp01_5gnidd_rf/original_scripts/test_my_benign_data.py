import glob
import os
import joblib
import pandas as pd


# ============================================================
# LOAD SAVED 5G-NIDD MODEL
# ============================================================

rf = joblib.load("5gnidd_rf_model.joblib")
features = joblib.load("5gnidd_features.joblib")
medians = joblib.load("5gnidd_training_medians.joblib")

print("Loaded saved 5G-NIDD model.")
print("No training will be performed.\n")


# ============================================================
# TEST YOUR BENIGN CSV FILES
# ============================================================

results = []

csv_files = sorted(glob.glob("features_csv/*.csv"))

print("CSV files found:", len(csv_files))
print()


for csv_file in csv_files:

    capture = os.path.basename(csv_file)

    try:
        df = pd.read_csv(csv_file, low_memory=False)
    except Exception as e:
        print("FAILED:", capture, e)
        continue

    if len(df) == 0:
        print("SKIPPING EMPTY:", capture)
        continue


    # --------------------------------------------------------
    # Recreate categorical features exactly as required
    # --------------------------------------------------------

    proto = (
        df["Proto"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    state = (
        df["State"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    df["Proto_tcp"] = (proto == "tcp").astype(int)
    df["Proto_udp"] = (proto == "udp").astype(int)
    df["Proto_icmp"] = (proto == "icmp").astype(int)

    df["State_RST"] = (state == "RST").astype(int)
    df["State_INT"] = (state == "INT").astype(int)


    # --------------------------------------------------------
    # Convert numeric columns
    # --------------------------------------------------------

    numeric_cols = [
        "Seq",
        "Offset",
        "sTtl",
        "AckDat",
        "TcpRtt"
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )


    # --------------------------------------------------------
    # Select same model features
    # --------------------------------------------------------

    X = df[features].copy()

    # IMPORTANT:
    # use medians learned from 5G-NIDD training data
    X = X.fillna(medians)


    # --------------------------------------------------------
    # PREDICT ONLY
    # --------------------------------------------------------

    pred = rf.predict(X)

    total = len(pred)
    benign = int((pred == 0).sum())
    malicious = int((pred == 1).sum())

    # Every one of your files is known benign,
    # therefore malicious predictions are false positives.
    fpr = malicious / total * 100


    results.append({
        "Capture": capture,
        "Total_Flows": total,
        "Predicted_Benign": benign,
        "Predicted_Malicious": malicious,
        "False_Positive_Rate_Percent": fpr
    })


    print(
        f"{capture:40s} "
        f"Flows={total:6d} "
        f"Benign={benign:6d} "
        f"Malicious={malicious:6d} "
        f"FPR={fpr:8.3f}%"
    )


# ============================================================
# SUMMARY
# ============================================================

results = pd.DataFrame(results)

results = results.sort_values(
    "False_Positive_Rate_Percent",
    ascending=False
)

results.to_csv(
    "my_benign_test_results.csv",
    index=False
)


total_flows = results["Total_Flows"].sum()
total_false_positives = results["Predicted_Malicious"].sum()

overall_fpr = (
    total_false_positives / total_flows * 100
)


print("\n========================================")
print("OVERALL RESULTS")
print("========================================")

print("Captures tested       :", len(results))
print("Total benign flows    :", total_flows)
print("False positives       :", total_false_positives)
print(f"Overall FPR           : {overall_fpr:.4f}%")

print("\nSaved: my_benign_test_results.csv")
