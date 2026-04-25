from ..models.models import RegressorModels
from ..utils import load_config, read_parquet, save_joblib, load_joblib


def test():
    x_test = read_parquet("x_test")
    y_test = read_parquet("y_test")
    a = load_joblib("linear_regression")
    b = RegressorModels()
    
    b._print_model_evaluation(a , x_test, y_test)
    pass
    