"""
Fix the existing dataset by converting labels to 0/1.
"""
import pandas as pd
import numpy as np

# Load your broken dataset
df = pd.read_csv("data/raw/dataset.csv")

print("Original dataset info:")
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print(f"\nLabel column unique values: {sorted(df['Label'].unique())[:10]}")

# Fix the Label column
# Convert to integer: values close to 0 become 0, values close to 1 become 1
df['Label'] = df['Label'].apply(lambda x: 0 if abs(x) < 0.5 else 1)

# Alternative: Round to nearest integer
# df['Label'] = df['Label'].round().astype(int)

print(f"\nFixed dataset info:")
print(f"Normal samples (0): {(df['Label'] == 0).sum()}")
print(f"Anomaly samples (1): {(df['Label'] == 1).sum()}")

# Save fixed dataset
df.to_csv("data/raw/dataset_fixed.csv", index=False)
print(f"\nFixed dataset saved to: data/raw/dataset_fixed.csv")

# Also update main.py to use the fixed dataset
with open("main.py", "r") as f:
    content = f.read()

# Replace dataset path if needed
content = content.replace('dataset_path = "data/raw/dataset.csv"', 
                         'dataset_path = "data/raw/dataset_fixed.csv"')

with open("main.py", "w") as f:
    f.write(content)

print("Updated main.py to use fixed dataset")
print("\nNow run: python main.py")