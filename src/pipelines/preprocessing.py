from ..utils import load_config, save_parquet, read_parquet, save_joblib
from ..features.preprocessing import CategoricalPreprocessor, NumericalPreprocessor

def preprocessing():
    x_train = read_parquet("x_train")
    x_test = read_parquet("x_test")
    y_train = read_parquet("y_train")
    y_test = read_parquet("y_test")
    config = load_config()
    ordinal = config['features']['ordinal_encoding_columns_and_categories']
    one_hot = config['features']['one_hot_encoding_columns']
    range_and_type = config['features']['range_and_type']
    standard_scaler_columns = config['features']['standard_scaler_columns']
    nan_handling_strategy = config['features']['nan_handling_strategy']


    categorical_preprocessor = CategoricalPreprocessor(ordinal, one_hot)
    numerical_preprocessor = NumericalPreprocessor(range_and_type, standard_scaler_columns, nan_handling_strategy)
    
    
    x_train = categorical_preprocessor.fit_transform(x_train)
    x_train = numerical_preprocessor.fit_transform(x_train)


    x_test = categorical_preprocessor.transform(x_test)
    x_test = numerical_preprocessor.transform(x_test)
    
    if nan_handling_strategy == 'drop':
        x_train, y_train = numerical_preprocessor.sync_id(x_train, y_train)
        x_test, y_test = numerical_preprocessor.sync_id(x_test, y_test)
        
    
    save_parquet(x_train , "x_train")
    save_parquet(y_train , "y_train")
    save_parquet(x_test , "x_test")
    save_parquet(y_test , "y_test")
    save_joblib(categorical_preprocessor, "categorical_preprocessor")
    save_joblib(numerical_preprocessor, "numerical_preprocessor")
