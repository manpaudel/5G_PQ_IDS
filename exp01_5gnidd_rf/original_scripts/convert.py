import pandas as pd

# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------
df = pd.read_csv("Combined.csv", low_memory=False)

print("Original shape:", df.shape)

# --------------------------------------------------
# 2. Remove accidental CSV index column if present
# --------------------------------------------------
unnamed = [c for c in df.columns if c.startswith("Unnamed")]

if unnamed:
    df = df.drop(columns=unnamed)

# --------------------------------------------------
# 3. Match authors' preprocessing
# Authors explicitly removed dDSb
# --------------------------------------------------
if "dDSb" in df.columns:
    df = df.drop(columns=["dDSb"])

# --------------------------------------------------
# 4. Categorical network features
# Kaggle copy is missing Flgs, so encode the
# remaining four used by the original authors
# --------------------------------------------------
categorical_cols = [
    "Proto",
    "State",
    "Cause",
    "sDSb"
]

print("\nEncoding:", categorical_cols)

# Treat missing values as their own category
df[categorical_cols] = df[categorical_cols].fillna("Missing")

# One-hot encode
df_encoded = pd.get_dummies(
    df,
    columns=categorical_cols,
    dtype="uint8"
)

# --------------------------------------------------
# 5. IMPORTANT:
# Do NOT encode/remove labels yet.
# We need them for later experiments.
# --------------------------------------------------
print("\nEncoded shape:", df_encoded.shape)

print("\nRemaining object columns:")
print(df_encoded.select_dtypes(include="object").columns.tolist())

# --------------------------------------------------
# 6. Save
# --------------------------------------------------
df_encoded.to_csv("Encoded.csv", index=False)

print("\nSaved: Encoded.csv")