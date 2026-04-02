from pathlib import Path
import pandas as pd


def load_raw_dataset(raw_data_path:Path|str) -> pd.DataFrame:
    df = pd.read_csv(raw_data_path)
    return df
