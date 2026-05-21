from ..models.models import RegressorModels
from ..utils import load_config, read_parquet, save_joblib


def train():
    config = load_config()
    x_train = read_parquet("x_train")
    y_train = read_parquet("y_train")
    x_test = read_parquet("x_test")
    y_test = read_parquet("y_test")
    
    model_trainer = RegressorModels()
    
    model_names = ['linear_regression', 'decision_tree_regressor', 'random_forest_regressor']

    for model_name in model_names:
        parameters = dict()
        model_dict = config['models'][model_name]
        if model_dict['use']:
            if model_dict['tunning_method'] == 'self_tune':
                parameters = model_dict['self_tune']
            elif model_dict['tunning_method'] == 'grid_search_cv':
                parameters = model_dict['grid_search_cv']
            else:
                raise ValueError("not valid tunning_method category")
        else:
            continue
        
        model = model_trainer.model_training(
            model_name=model_name,
            x_train=x_train, 
            y_train=y_train, 
            parameters=parameters,
        )
        save_joblib(model, model_name)
        
    

