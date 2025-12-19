import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns

# ============================
# LOAD DATA
# ============================
df = pd.read_csv("Dataset .csv")
df.columns = [c.strip() for c in df.columns]

# ============================
# TARGET VARIABLE
# ============================
df["Primary Cuisine"] = df["Cuisines"].fillna("").str.split(",").str[0]

# Remove rare cuisines (optional but recommended)
top_cuisines = df["Primary Cuisine"].value_counts().head(10).index
df = df[df["Primary Cuisine"].isin(top_cuisines)]

# ============================
# FEATURE SELECTION
# ============================
features = [
    "City",
    "Price range",
    "Average Cost for two",
    "Has Online delivery",
    "Has Table booking",
    "Aggregate rating",
    "Votes"
]

X = df[features]
y = df["Primary Cuisine"]

# ============================
# PREPROCESSING
# ============================
numeric_features = [
    "Price range",
    "Average Cost for two",
    "Aggregate rating",
    "Votes"
]

categorical_features = [
    "City",
    "Has Online delivery",
    "Has Table booking"
]

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# ============================
# TRAIN-TEST SPLIT
# ============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ============================
# MODEL
# ============================
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ))
])

# Train
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# ============================
# EVALUATION
# ============================
print("\n=== MODEL PERFORMANCE ===\n")
print("Accuracy:", round(accuracy_score(y_test, y_pred), 3))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ============================
# CONFUSION MATRIX
# ============================
cm = confusion_matrix(y_test, y_pred, labels=top_cuisines)

plt.figure(figsize=(10, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=top_cuisines,
    yticklabels=top_cuisines,
    cmap="Blues"
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Cuisine Classification Confusion Matrix")
plt.tight_layout()
plt.show()
