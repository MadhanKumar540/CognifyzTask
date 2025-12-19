import pandas as pd
import joblib

# Load model
model = joblib.load("best_restaurant_rating_model.joblib")
print("Loaded model!\n")

# Load your short dataset
df = pd.read_csv("sample_test_data.csv")
print(f"Model expects {len(model.feature_names_in_)} features.\n")

# Ensure all required columns exist
required_cols = model.feature_names_in_

missing_cols = set(required_cols) - set(df.columns)
if missing_cols:
    print("Adding missing columns:", missing_cols)
    for col in missing_cols:
        # If Address or any text column is missing, fill with empty string
        df[col] = ""

# Reorder columns to match model training order
df = df[required_cols]

# Predict
y_pred = model.predict(df)

print("\nPredictions generated successfully!")
print(y_pred[:10])
