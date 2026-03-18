from pathlib import Path
import yaml
import pandas as pd
import joblib
from typing import Any

def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_config() -> dict:
    config_path = get_project_root() / "configs" / "config.yaml"
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def save_parquet(df: pd.DataFrame, filename: str) -> None:
    config = load_config()
    parquet_path = (
        get_project_root() 
        / config["paths"]["processed_dir"] 
        / config["parquet_names"][filename]
    )
    df.to_parquet(parquet_path, engine="pyarrow", compression="snappy")


def read_parquet(filename: str) -> pd.DataFrame:
    config = load_config()
    parquet_path = (get_project_root() 
        / config["paths"]["processed_dir"] 
        / config["parquet_names"][filename]
    )
    return pd.read_parquet(parquet_path, engine="pyarrow")


def save_joblib(obj: Any, filename: str) -> None:
    config = load_config()
    joblib_path = (
        get_project_root()
        / config["paths"]["models_dir"]
        / config["joblib_names"][filename]
    )
    joblib.dump(obj, joblib_path)


def load_joblib(filename: str) -> Any:
    config = load_config()
    joblib_path = (
        get_project_root()
        / config["paths"]["models_dir"]
        / config["joblib_names"][filename]
    )
    return joblib.load(joblib_path)