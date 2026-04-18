from ..utils import load_config, read_parquet, save_joblib
from ..models.models import ModelTrainer


def train():
    config = load_config()
    models_cfg = config["models"]

    x_train = read_parquet("x_train")
    y_train = read_parquet("y_train")
    x_test = read_parquet("x_test")
    y_test = read_parquet("y_test")
    pass