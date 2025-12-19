# restaurant_rating_model.py (CLEAN + FIXED)

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# ---------------- User settings ----------------
DATA_PATH = "C:/Users/amadh/Downloads/Dataset .csv"
TARGET = "Aggregate rating"
RANDOM_STATE = 42
TEST_SIZE = 0.2
# ------------------------------------------------

# 1. Load Dataset
df = pd.read_csv(DATA_PATH)
df.columns = [c.strip() for c in df.columns]

print("Loaded shape:", df.shape)
print(df.columns.tolist())

if TARGET not in df.columns:
    raise ValueError(f"Target '{TARGET}' not found. Available: {df.columns.tolist()}")

print("\nTarget summary:\n", df[TARGET].describe())

# 2. Drop useless text columns
DROP_COLS = [
    "Address", "Location", "Locality", "City", "Cuisines", 
    "Restaurant Name", "Country Code"
]

for col in DROP_COLS:
    if col in df.columns:
        print("Dropping:", col)
        df.drop(columns=[col], inplace=True)

# 3. Drop ID-like columns
id_cols = [c for c in df.columns if "id" in c.lower()]
for c in id_cols:
    print("Dropping ID-like column:", c)
    df.drop(columns=[c], inplace=True)

# 4. Identify numeric + categorical
numeric_features = []
categorical_features = []

for col in df.columns:
    if col == TARGET:
        continue
    if df[col].dtype.kind in "bifc":
        numeric_features.append(col)
    else:
        categorical_features.append(col)

# Convert numeric-like categoricals
for col in categorical_features.copy():
    converted = pd.to_numeric(
        df[col].astype(str).str.replace("[^0-9.-]", "", regex=True),
        errors="coerce"
    )
    if converted.notna().sum() > len(df) * 0.5:
        print("Converted to numeric:", col)
        df[col] = converted
        numeric_features.append(col)
        categorical_features.remove(col)

numeric_features = [c for c in numeric_features if c != TARGET]
categorical_features = [c for c in categorical_features if c != TARGET]

# Split categorical by cardinality
low_card = [c for c in categorical_features if df[c].nunique() <= 10]
high_card = [c for c in categorical_features if df[c].nunique() > 10]

print("\nFinal Feature Split:")
print("Numeric:", numeric_features)
print("Low-card categorical:", low_card)
print("High-card categorical:", high_card)

# 5. Preprocessing pipelines
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_low_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

categorical_high_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
    ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat_low", categorical_low_transformer, low_card),
        ("cat_high", categorical_high_transformer, high_card)
    ],
    remainder="drop"
)

# 6. Train-test split
X = df.drop(columns=[TARGET])
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)

print("\nTrain:", X_train.shape, "Test:", X_test.shape)

# 7. Models
lr_model = Pipeline([
    ("pre", preprocessor),
    ("model", LinearRegression())
])

rf_model = Pipeline([
    ("pre", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ))
])

# Train both
lr_model.fit(X_train, y_train)
rf_model.fit(X_train, y_train)

# Evaluate
lr_pred = lr_model.predict(X_test)
rf_pred = rf_model.predict(X_test)

rmse_lr = np.sqrt(mean_squared_error(y_test, lr_pred))
rmse_rf = np.sqrt(mean_squared_error(y_test, rf_pred))

r2_lr = r2_score(y_test, lr_pred)
r2_rf = r2_score(y_test, rf_pred)

print(f"\nLinear Regression -> RMSE: {rmse_lr:.4f}, R2: {r2_lr:.4f}")
print(f"Random Forest     -> RMSE: {rmse_rf:.4f}, R2: {r2_rf:.4f}")

# 8. Feature Name Extraction
def get_feature_names(pipeline):
    pre = pipeline.named_steps["pre"]
    final = []

    # numeric
    final.extend(numeric_features)

    # low card: one-hot names
    if low_card:
        ohe = pre.named_transformers_["cat_low"].named_steps["onehot"]
        final.extend(ohe.get_feature_names_out(low_card))

    # high card: ordinal encoder outputs 1 value per column
    final.extend(high_card)

    return final

feat_names = get_feature_names(rf_model)
print("\nFinal Transformed Feature Count:", len(feat_names))

# 9. Permutation Importance (fixed)
perm = permutation_importance(
    rf_model, X_test, y_test,
    n_repeats=10, random_state=42
)

values = perm.importances_mean
min_len = min(len(values), len(feat_names))
feat_names = feat_names[:min_len]
values = values[:min_len]

importances = pd.Series(values, index=feat_names).sort_values(ascending=False)

print("\nTop 20 Features:")
print(importances.head(20))

# 10. Plot actual vs predicted
plt.figure(figsize=(6, 6))
sns.scatterplot(x=y_test, y=rf_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
plt.xlabel("Actual Rating")
plt.ylabel("Predicted Rating")
plt.title("Actual vs Predicted (Random Forest)")
plt.tight_layout()
plt.show()

# 11. Feature importance plot
plt.figure(figsize=(8, 6))
importances.head(20).plot(kind="barh")
plt.title("Top 20 Features")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# 12. Save model
best_model = rf_model if r2_rf >= r2_lr else lr_model
joblib.dump(best_model, "best_restaurant_rating_model.joblib")
print("\nSaved: best_restaurant_rating_model.joblib")

# 13. Final summary
print("\n=== FINAL METRICS ===")
print(f"Linear Regression -> RMSE: {rmse_lr:.4f}, R2: {r2_lr:.4f}")
print(f"Random Forest     -> RMSE: {rmse_rf:.4f}, R2: {r2_rf:.4f}")
