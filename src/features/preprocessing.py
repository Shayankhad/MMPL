from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np
from pandas import Series
from sklearn.base import BaseEstimator, TransformerMixin


class CategoricalPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, ordinal:list[list], one_hot:list) -> None:
        self.ordinal_categories = [ordinal_row[1:] for ordinal_row in ordinal]
        self.ordinal_columns = [ordinal_row[0] for ordinal_row in ordinal]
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
    def __init__(self, range_and_type:list[list], standard_scaler_columns:list, nan_handling_strategy:str) -> None:
        self.range_and_type = range_and_type
        self.standard_scaler_columns = standard_scaler_columns
        self.nan_handling_strategy = nan_handling_strategy
        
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
        
        for row in self.range_and_type:
            col = row[0]
            low = row[1]
            high = row[2]
            if col in X.columns:
                X[col] = self._polish_range(X[col], low, high)

        return X


    def _fit_handle_nan(self, X:pd.DataFrame) -> None: 
        if self.nan_handling_strategy == "do_nothing":
            return
        if self.nan_handling_strategy == "drop":
            return
        self.imputer = SimpleImputer(strategy=self.nan_handling_strategy)
        self.imputer.fit(X)

        
    def _transform_handle_nan(self, X:pd.DataFrame) -> pd.DataFrame:
        if self.nan_handling_strategy == "do_nothing":
            pass
        elif self.nan_handling_strategy == "drop":
            X.dropna(inplace=True)
        else:     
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
            columns=self.standard_scaler_columns,
            index=X.index
        )
        return X
        
        
    def _reduce_memory(self, X:pd.DataFrame) -> pd.DataFrame:
        for row in self.range_and_type:
            col = row[0]
            dtype = row[3]
            if col in X.columns:
                X[col] = X[col].astype(dtype)
            
        return X

    def sync_id(self, X:pd.DataFrame, y:pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        X = X.copy()
        y = y.copy()
        common_indices = X.index.intersection(y.index)

        X = X.loc[common_indices]
        y = y.loc[common_indices]
        return X, y