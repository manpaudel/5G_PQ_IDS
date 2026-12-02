import pandas as pd

df = pd.read_csv("Combined.csv", index_col=0, low_memory=False)

print("Shape:", df.shape)

print("\nColumns:")
for i, col in enumerate(df.columns):
    print(i, repr(col))

print("\nLabels:")
print(df["Label"].value_counts())

print("\nAttack types:")
print(df["Attack Type"].value_counts())

print("\nAttack tools:")
print(df["Attack Tool"].value_counts())

print("\nHas Flgs?", "Flgs" in df.columns)
print("Has dDSb?", "dDSb" in df.columns)