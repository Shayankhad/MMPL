from ..models.models import RegressorModels
from ..utils import load_config, read_parquet, save_joblib, load_joblib
from sklearn.linear_model import LinearRegression


def test():
    x_test = read_parquet("x_test")
    y_test = read_parquet("y_test")
    a = LinearRegression()
    b = RegressorModels()
    scoring = [
        'r2',
        'neg_root_mean_squared_error',
        'neg_mean_absolute_error'
    ]
    res = b._cross_val(a, x_test, y_test, 5, scoring=scoring )
    print(res)
    