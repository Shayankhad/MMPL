from pathlib import Path
import yaml
import pandas as pd
import joblib
from typing import Any
import os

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
        / (filename + '.parquet')
    )
    df.to_parquet(parquet_path, engine="pyarrow", compression="snappy")


def read_parquet(filename: str) -> pd.DataFrame:
    config = load_config()
    parquet_path = (get_project_root() 
        / config["paths"]["processed_dir"] 
        / (filename + '.parquet')
    )
    return pd.read_parquet(parquet_path, engine="pyarrow")


def save_joblib(obj: Any, filename: str) -> None:
    config = load_config()
    joblib_path = (
        get_project_root()
        / config["paths"]["models_dir"]
        / (filename + '.joblib')
    )
    joblib.dump(obj, joblib_path)


def load_joblib(filename: str) -> Any:
    config = load_config()
    joblib_path = (
        get_project_root()
        / config["paths"]["models_dir"]
        / (filename + '.joblib')
    )
    return joblib.load(joblib_path)

def remove_all_parquet() -> None:
    config = load_config()

    parquet_path = (
        get_project_root()
        / config["paths"]["processed_dir"]
    )

    for file in parquet_path.glob("*.parquet"):
        file.unlink()

def remove_all_joblib() -> None:
    config = load_config()

    joblib_dir = (
        get_project_root()
        / config["paths"]["models_dir"]
    )

    for file in joblib_dir.glob("*.joblib"):
        file.unlink()
