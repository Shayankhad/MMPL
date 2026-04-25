from ..models.models import RegressorModels
from ..utils import load_config, read_parquet, save_joblib


def train():
    config = load_config()
    x_train = read_parquet("x_train")
    y_train = read_parquet("y_train")
    x_test = read_parquet("x_test")
    y_test = read_parquet("y_test")
    
    model_trainer = RegressorModels()
    available_models = config['models']['available_models']
    use_and_tunning = config['models']['train_models']['use_witch_models_and_auto_tunning']
    
    for model_name in available_models:
        if use_and_tunning[model_name][0] == True:
            if use_and_tunning[model_name][1] == False:
                parameters = config['models']['train_models'][model_name]
                model = model_trainer.model_training(
                    model_name,
                    x_train=x_train, 
                    y_train=y_train, 
                    parameters=parameters,
                )
                save_joblib(model, model_name)
            else:
                pass