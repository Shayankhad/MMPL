from ..models.models import RegressorModels
from ..utils import load_config, read_parquet, save_joblib, load_joblib
from sklearn.linear_model import LinearRegression


def test():
    x_test = read_parquet("x_test")
    y_test = read_parquet("y_test")
    b = RegressorModels()
    param_grid = {
        "fit_intercept": [True],
        "positive": [False]
    }
    res = b.gridsearch_train_linear_regression(
        x_test,
        y_test,
        param_grid,
        scoring="neg_mean_squared_error",
        n_jobs=-1,
        cv=5
    )

    print(res)
    