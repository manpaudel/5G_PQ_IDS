import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif

# --------------------------------------------------
# 1. Load encoded dataset
# --------------------------------------------------
df = pd.read_csv("Encoded.csv", low_memory=False)

print("Loaded shape:", df.shape)

# --------------------------------------------------
# 2. Remove columns that must NOT be model inputs
# --------------------------------------------------
drop_cols = [
    "Attack Type",
    "Attack Tool",
    "sVid",
    "dVid",
    "54"
]

drop_cols = [c for c in drop_cols if c in df.columns]

df = df.drop(columns=drop_cols)

print("Dropped:", drop_cols)

# --------------------------------------------------
# 3. Separate features and binary target
# --------------------------------------------------
X = df.drop(columns=["Label"])

y = df["Label"].map({
    "Benign": 0,
    "Malicious": 1
})

# Make sure all feature columns are numeric
print("Non-numeric feature columns:")
print(X.select_dtypes(exclude=np.number).columns.tolist())

# --------------------------------------------------
# 4. Replace missing values with median
# --------------------------------------------------
X = X.fillna(X.median(numeric_only=True))

# --------------------------------------------------
# 5. 70/30 split like the paper
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=0
)

print("\nTraining samples:", len(X_train))
print("Testing samples :", len(X_test))

# --------------------------------------------------
# 6. Remove zero-variance features
# --------------------------------------------------
constant_cols = [
    col for col in X_train.columns
    if X_train[col].nunique() <= 1
]

X_train = X_train.drop(columns=constant_cols)
X_test = X_test.drop(columns=constant_cols)

print("\nZero-variance features removed:")
print(constant_cols)

# --------------------------------------------------
# 7. ANOVA F-score ranking
# --------------------------------------------------
selector = SelectKBest(
    score_func=f_classif,
    k="all"
)

selector.fit(X_train, y_train)

feature_scores = pd.DataFrame({
    "Feature": X_train.columns,
    "F_Score": selector.scores_
})

feature_scores = feature_scores.sort_values(
    by="F_Score",
    ascending=False
)

print("\nTOP 25 FEATURES:")
print(feature_scores.head(25).to_string(index=False))

# --------------------------------------------------
# 8. Save ranking
# --------------------------------------------------
feature_scores.to_csv(
    "feature_ranking.csv",
    index=False
)

# Top 10
top10 = feature_scores.head(10)["Feature"].tolist()

print("\nTOP 10:")
for i, feature in enumerate(top10, start=1):
    print(i, feature)