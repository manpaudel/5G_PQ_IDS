import pandas as pd

df = pd.read_csv("Combined.csv", low_memory=False)

print("Shape:", df.shape)

print("\nLabel distribution:")
print(df["Label"].value_counts())

print("\nAttack Type distribution:")
print(df["Attack Type"].value_counts())

print("\nObject/categorical columns:")
for col in df.select_dtypes(include=["object"]).columns:
    print(
        col,
        "| unique =", df[col].nunique(dropna=True),
        "| examples =", df[col].dropna().unique()[:10]
    )