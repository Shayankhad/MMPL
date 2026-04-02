from pathlib import Path
import pandas as pd
from ..utils import load_config, get_project_root, save_parquet

def load_raw_dataset(raw_data_path:Path|str) -> pd.DataFrame:
    df = pd.read_csv(raw_data_path)
    save_parquet(df, "df")
    return df


def load_data():
    config = load_config()
    raw_data_path = get_project_root() / Path(config["paths"]["raw_dataset"])
    load_raw_dataset(raw_data_path)