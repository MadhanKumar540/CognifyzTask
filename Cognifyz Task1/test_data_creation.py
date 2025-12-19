import pandas as pd

# Load your original dataset
df = pd.read_csv("C:/Users/amadh/Downloads/Dataset .csv")   # <-- change to your actual file name

# Take a random sample of 1900 rows
df_short = df.sample(n=1900, random_state=42)

# Save the short dataset
df_short.to_csv("sample_test_data.csv", index=False)

print("Short dataset created! Saved as 'sample_test_data.csv'")
print("Original size:", len(df))
print("New size:", len(df_short))
