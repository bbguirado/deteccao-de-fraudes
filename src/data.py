from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
FEATURES = ["Time", *(f"V{i}" for i in range(1, 29)), "Amount"]


def load():
    path = ROOT / "data/raw/creditcard.csv"
    df = pd.read_csv(path if path.exists() else URL)
    if list(df) != FEATURES + ["Class"] or df.isna().any().any():
        raise ValueError("Verifique as colunas e os valores ausentes da base.")
    if not path.exists():
        df.to_csv(path, index=False)
    return df.drop_duplicates().sort_values("Time", kind="stable").reset_index(drop=True)


def split(df):
    time = df.Time
    a, b = (time.searchsorted(time.iloc[len(df)*k//5]) for k in (3, 4))
    if not 0 < a < b < len(df):
        raise ValueError("Períodos insuficientes")
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]
