from ..models.models import RegressorModels
from ..utils import load_config, read_parquet, save_joblib


def train():
    config = load_config()
    x_train = read_parquet("x_train")
    y_train = read_parquet("y_train")
    x_test = read_parquet("x_test")
    y_test = read_parquet("y_test")
    
    model_trainer = RegressorModels()
    
    use_witch_models = config['models']['train_models']['use_witch_models']
    if use_witch_models['linear_regression']:
        linear_regression_params = config['models']['train_models']['linear_regression']
        model_trainer.train_linear_regression(
            x_train=x_train, 
            y_train=y_train, 
            parameters=linear_regression_params,
        )
        
    if use_witch_models['decision_tree_regressor']:
        decision_tree_regressor_params = config['models']['train_models']['decision_tree_regressor']
        model_trainer.train_decision_tree_regressor(
            x_train=x_train, 
            y_train=y_train, 
            parameters=decision_tree_regressor_params,
        )
        
    if use_witch_models['random_forest_regressor']:
        random_forest_regressor_params = config['models']['train_models']['random_forest_regressor']
        model_trainer.train_random_forest_regressor(
            x_train=x_train, 
            y_train=y_train, 
            parameters=random_forest_regressor_params,
        )
        
    for name, models_obj in model_trainer.trained_models.items():
        save_joblib(models_obj, name)
