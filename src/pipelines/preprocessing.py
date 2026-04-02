from ..utils import load_config, save_parquet, read_parquet, save_joblib
from ..features.preprocessing import CategoricalPreprocessor, NumericalPreprocessor

def preprocessing():
    x_train = read_parquet("x_train")
    config = load_config()
    ordinal = config['features']['ordinal_encoding_columns_and_categories']
    one_hot = config['features']['one_hot_encoding_columns']
    range_and_type = config['features']['range_and_type']
    standard_scaler_columns = config['features']['standard_scaler_columns']


    categorical_preprocessor = CategoricalPreprocessor(ordinal, one_hot)
    numerical_preprocessor = NumericalPreprocessor(range_and_type, standard_scaler_columns)
    
    
    x_train = categorical_preprocessor.fit_transform(x_train)
    x_train = numerical_preprocessor.fit_transform(x_train)
    
    
    save_parquet(x_train , "x_train")
    save_joblib(categorical_preprocessor, "categorical_preprocessor")
    save_joblib(numerical_preprocessor, "numerical_preprocessor")
