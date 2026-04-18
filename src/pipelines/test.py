from ..models.models import ModelTrainer
from ..utils import load_config, read_parquet, save_joblib, load_joblib


def test():
    x_test = read_parquet("x_test")
    y_test = read_parquet("y_test")
    reg = load_joblib("linear_regression")
    modele_trainer = ModelTrainer()
    modele_trainer._print_model_evaluation(x_test, y_test, reg)
    