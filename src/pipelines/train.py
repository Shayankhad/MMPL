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
    available_models = config['models']['available_models']
    for model_name in available_models:
        if use_witch_models[model_name]:
            linear_regression_params = config['models']['train_models'][model_name]
            model = model_trainer.train_model(
                model_name,
                x_train=x_train, 
                y_train=y_train, 
                parameters=linear_regression_params,
            )
            save_joblib(model, model_name)
        
        

