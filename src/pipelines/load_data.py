from ..utils import load_config, get_project_root, save_parquet
from ..data.load_data import load_raw_dataset
from pathlib import Path


def load_data():
    config = load_config()
    raw_data_path = get_project_root() / Path(config["paths"]["raw_dataset"])
    df = load_raw_dataset(raw_data_path)
    save_parquet(df, "df")