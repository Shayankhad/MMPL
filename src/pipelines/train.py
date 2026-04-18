from ..models.models import ModelTrainer
from ..utils import load_config, read_parquet, save_joblib


def train():
    config = load_config()
    x_train = read_parquet("x_train")
    y_train = read_parquet("y_train")
    x_test = read_parquet("x_test")
    y_test = read_parquet("y_test")
    
    model_trainer = ModelTrainer()
    
    linear_regression_params = config['models']['train_models']['linear_regression']
    model_trainer.train_linear_regression(
        x_train=x_train, 
        y_train=y_train, 
        parameters=linear_regression_params,
    )
    decision_tree_regressor_params = config['models']['train_models']['decision_tree_regressor']
    model_trainer.train_decision_tree_regressor(
        x_train=x_train, 
        y_train=y_train, 
        parameters=decision_tree_regressor_params,
    )
    random_forest_regressor_params = config['models']['train_models']['random_forest_regressor']
    model_trainer.train_random_forest_regressor(
        x_train=x_train, 
        y_train=y_train, 
        parameters=random_forest_regressor_params,
    )
    model_trainer.evaluate(x_test=x_test, y_test=y_test)
    for name, models_obj in model_trainer.trained_models.items():
        save_joblib(models_obj, name)
