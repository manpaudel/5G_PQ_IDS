import glob
import os
import joblib
import pandas as pd


# ============================================================
# LOAD SAVED LEAKAGE-REDUCED MODEL
# ============================================================

rf = joblib.load("5gnidd_rf_no_seq_offset.joblib")
features = joblib.load("5gnidd_features_no_seq_offset.joblib")
medians = joblib.load("5gnidd_medians_no_seq_offset.joblib")

print("Loaded leakage-reduced 5G-NIDD model.")
print("No training will be performed.\n")


results = []

for csv_file in sorted(glob.glob("features_csv/*.csv")):

    capture = os.path.basename(csv_file)

    try:
        df = pd.read_csv(csv_file, low_memory=False)
    except pd.errors.EmptyDataError:
        # 0-byte CSV: the source pcap had no packets
        print("SKIPPING EMPTY:", capture)
        continue
    except Exception as e:
        print("FAILED:", capture, e)
        continue

    if len(df) == 0:
        print("SKIPPING EMPTY:", capture)
        continue


    # --------------------------------------------------------
    # Recreate categorical features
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
    df["State_ECO"] = (state == "ECO").astype(int)


    # --------------------------------------------------------
    # Convert numeric fields
    # --------------------------------------------------------

    numeric_cols = [
        "sTtl",
        "AckDat",
        "TcpRtt",
        "sMeanPktSz"
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )


    # --------------------------------------------------------
    # Select EXACT saved feature set
    # --------------------------------------------------------

    X = df[features].copy()

    # Use training medians from 5G-NIDD
    X = X.fillna(medians)


    # --------------------------------------------------------
    # TEST ONLY
    # --------------------------------------------------------

    pred = rf.predict(X)

    total = len(pred)
    benign = int((pred == 0).sum())
    malicious = int((pred == 1).sum())

    # All your captures are known benign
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
    "my_benign_no_seq_offset_results.csv",
    index=False
)

total_flows = results["Total_Flows"].sum()
total_fp = results["Predicted_Malicious"].sum()

overall_fpr = total_fp / total_flows * 100

print("\n========================================")
print("OVERALL RESULTS")
print("========================================")

print("Captures tested       :", len(results))
print("Total benign flows    :", total_flows)
print("False positives       :", total_fp)
print(f"Overall FPR           : {overall_fpr:.4f}%")

print("\nSaved: my_benign_no_seq_offset_results.csv")
