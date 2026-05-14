from ..models.models import RegressorModels
from ..utils import load_config, read_parquet, save_joblib


def train():
    config = load_config()
    x_train = read_parquet("x_train")
    y_train = read_parquet("y_train")
    x_test = read_parquet("x_test")
    y_test = read_parquet("y_test")
    
    model_trainer = RegressorModels()
    use_model = config['models']['use_model']
    auto_tunning = config['models']['train_models']['auto_tunning']
    
    for model_name in use_model:
        if not auto_tunning[model_name]:
            parameters = config['models']['train_models'][model_name]
            model = model_trainer.model_training(
                model_name,
                x_train=x_train, 
                y_train=y_train, 
                parameters=parameters,
            )
            save_joblib(model, model_name)
