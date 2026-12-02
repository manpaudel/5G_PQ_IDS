import pandas as pd

df = pd.read_csv("my_benign_test_results.csv")

print(df.sort_values("Total_Flows", ascending=False).to_string(index=False))

print("\nFlow count statistics:")
print(df["Total_Flows"].describe())
