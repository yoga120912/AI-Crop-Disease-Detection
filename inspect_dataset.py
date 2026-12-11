import pandas as pd
from pathlib import Path

path = Path("data/train-00000-of-00001.parquet")
if not path.exists():
    raise SystemExit(f"Dataset not found: {path}\nPut your Parquet file inside the data folder.")

df = pd.read_parquet(path)
print("\nDATASET LOADED")
print("Rows, columns:", df.shape)
print("\nColumn names:", list(df.columns))
print("\nData types:\n", df.dtypes)
print("\nFirst rows:")
print(df.head(3).to_string())
for col in df.columns:
    print(f"\nColumn '{col}' sample type: {type(df[col].dropna().iloc[0]).__name__ if df[col].notna().any() else 'all missing'}")
    if df[col].notna().any():
        value = df[col].dropna().iloc[0]
        print("Sample value:", repr(value)[:500])
