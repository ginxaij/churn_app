import pandas as pd
from pathlib import Path
from src.schema import FEATURES, TARGET


def load_and_clean(csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # Standard clean-ups
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])
    # Coerce TotalCharges to numeric    (has blanks in dataset)
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    #print(df["TotalCharges"].isna().sum())
    # Strip whitespace in object cols
    for c in df.select_dtypes(include="object").columns:
        df[c] = df[c].astype(str).str.strip()
    # Fill numeric NaNs
    for c, t in FEATURES.items():
        if t == "numeric" and c in df.columns:
            df[c] = df[c].fillna(df[c].median())
    # Keep only needed columns + target
    cols = list(FEATURES.keys()) + [TARGET]
    df = df[cols]
    # Ensure target is binary 0/1
    df[TARGET] = (df[TARGET].astype(str).str.lower() == "yes").astype(int)
    return df
