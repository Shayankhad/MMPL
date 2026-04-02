from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np
from pandas import Series
from sklearn.base import BaseEstimator, TransformerMixin
from ..utils import load_config, save_parquet, read_parquet, save_joblib


class CategoricalPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, ordinal:dict, one_hot:list) -> None:
        self.ordinal_categories = list(ordinal.values())
        self.ordinal_columns = list(ordinal.keys())
        self.one_hot_columns = one_hot
        
    
    def fit(self, X:pd.DataFrame):
        self._fit_ordinal(X)
        self._fit_one_hot(X)
        return self
        
        
    def transform(self, X:pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X = self._transform_ordinal(X)
        X = self._transform_one_hot(X)
        return X


    def fit_transform(self, X:pd.DataFrame) -> pd.DataFrame:
        self.fit(X)
        return self.transform(X)

    def _fit_ordinal(self, X:pd.DataFrame) -> None:    
        self.ordinal_encoder = OrdinalEncoder(
            categories=self.ordinal_categories,
            encoded_missing_value=np.nan,
            handle_unknown='use_encoded_value',
            unknown_value=np.nan
        )
        self.ordinal_encoder.fit(X[self.ordinal_columns])
    
    
    def _fit_one_hot(self, X:pd.DataFrame) -> None:
        self.one_hot_encoder = OneHotEncoder(sparse_output=False)
        self.one_hot_encoder.fit(X[self.one_hot_columns])
    
    
    def _transform_ordinal(self, X:pd.DataFrame) -> pd.DataFrame:
        encoded_values = self.ordinal_encoder.transform(X[self.ordinal_columns])
        X[self.ordinal_columns] = pd.DataFrame(
            encoded_values,
            columns=self.ordinal_columns,
            index=X.index
        )
        return X
    

    def _transform_one_hot(self, X:pd.DataFrame) -> pd.DataFrame:
        encoded_values: np.ndarray = self.one_hot_encoder.transform(X[self.one_hot_columns]) # type: ignore because OneHotEncoder(sparse_output=False)
        X.drop(self.one_hot_columns, axis=1, inplace=True) 
        one_hot_new_cols = self.one_hot_encoder.get_feature_names_out(self.one_hot_columns)
        X[one_hot_new_cols] = pd.DataFrame(
            encoded_values,
            columns=one_hot_new_cols,
            index=X.index
        )
        return X


class NumericalPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, range_and_type:dict, standard_scaler_columns:list) -> None:
        self.range_and_type = range_and_type
        self.standard_scaler_columns = standard_scaler_columns
    
    def fit(self, X:pd.DataFrame):
        self._fit_handle_nan(X)
        self._fit_standard_scalar(X)
        return self
        
    
    def transform(self, X:pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X = self._range_calibration(X)
        X = self._transform_handle_nan(X)
        X = self._transform_standard_scalar(X)
        # X = self._reduce_memory(X)
        return X


    def fit_transform(self, X:pd.DataFrame) -> pd.DataFrame:
        self.fit(X)
        return self.transform(X)


    def _fit_standard_scalar(self, X:pd.DataFrame) -> None:
        self.standard_scalar = StandardScaler()
        self.standard_scalar.fit(X[self.standard_scaler_columns])


    def _polish_range(self, series:Series , down_range=None , up_range=None) -> Series:
                
        if down_range is not None:
            series = series.where(series >= down_range)
        if up_range is not None:
            series = series.where(series <= up_range)

        return series 
    
    
    def _range_calibration(self, X:pd.DataFrame) -> pd.DataFrame:
        for col, (low, high ,_) in self.range_and_type.items():
            if col in X.columns:
                X[col] = self._polish_range(X[col], low, high)
        return X


    def _fit_handle_nan(self, X:pd.DataFrame) -> None: 
        self.imputer = SimpleImputer(strategy='median')
        self.imputer.fit(X)

        
    def _transform_handle_nan(self, X:pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(
            self.imputer.transform(X),  # type: ignore
            columns=X.columns,
            index=X.index
        )
        return X
    
    
    def _transform_standard_scalar(self, X:pd.DataFrame) -> pd.DataFrame:
        scalar_arr = self.standard_scalar.transform(X[self.standard_scaler_columns])
        X[self.standard_scaler_columns] = pd.DataFrame(
            scalar_arr,
            columns=self.standard_scaler_columns
        )
        return X
        
        
    def _reduce_memory(self, X:pd.DataFrame) -> pd.DataFrame:
        for col, (_, _,dtype) in self.range_and_type.items():
            if col in X.columns:
                X[col] = X[col].astype(dtype)
        return X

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
