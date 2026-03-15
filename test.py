from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.preprocessing import OneHotEncoder
import pandas as pd
import numpy as np
from pandas import DataFrame
from pandas import Series
from sklearn.base import BaseEstimator, TransformerMixin

UINT8_MAX = 255
UINT16_MAX = 65535
RANGES_TYPES:dict = {
    'days_before_started_study': (0, UINT8_MAX, 'uint8'),
    'num_slides': (0, UINT16_MAX, 'uint16'),
    'num_assignments_done': (0, UINT8_MAX, 'uint8'),
    'avg_sleep_last_week': (0, 24, 'float32'),
    'coffee_cups_per_day': (0, 9, 'uint8'),
    'hours_studied_last_week': (0, 100, 'float32'),
    'avg_quiz_score': (0, 20, 'float32'),
    'midterm_score': (0, 20, 'float32'),
    'assignments_done_ratio': (0, 1, 'float32'),
    'class_attendance_ratio': (0, 1, 'float32'),
    'sleep_hours_before_exam': (0, 24, 'float32'),
    'stress_level': (1, 5, 'int8'),
    'ai_background': (0, 2, 'int8'),
    'mentality_type_memorization_heavy': (0, 1, 'int8'),
    'mentality_type_project_heavy': (0, 1, 'int8'),
    'mentality_type_theory_heavy': (0, 1, 'int8'),
    'exam_time_afternoon': (0, 1, 'int8'),
    'exam_time_evening': (0, 1, 'int8'),
    'exam_time_morning': (0, 1, 'int8'),
    'crisis_type_denial_mode': (0, 1, 'int8'),
    'crisis_type_no_issue': (0, 1, 'int8'),
    'crisis_type_panic_mode': (0, 1, 'int8'),
    'final_exam_score': (0, 20, 'float32')
}
ORDINAL_ENCODING_CATEGORIES = {
    'ai_background':['none', 'basic', 'strong']
}
ONE_HOT_ENCODING_COLUMNS = [
    'mentality_type', 'exam_time', 'crisis_type'
]

x_train = pd.read_parquet("x_train.parquet", engine='pyarrow')
y_train = pd.read_parquet("y_train.parquet", engine='pyarrow')


class MyDP(BaseEstimator, TransformerMixin):
    def __init__(self, ordinal:dict, one_hot:list) -> None:
        self.ordinal_categories = list(ordinal.values())
        self.ordinal_columns = list(ordinal.keys())
        self.one_hot_columns = one_hot
    
    
    def fit(self, X:DataFrame):
        self._fit_ordinal(X)
        self._fit_one_hot(X)
        self._fit_handle_nan(X)
        return self
        
        
    def transform(self, X:DataFrame) -> DataFrame:
        X = X.copy()
        X = self._transform_ordinal(X)
        X = self._transform_one_hot(X)
        X, _ = self._range_calibration(X)
        X, _ = self._transform_handle_nan(X)
        X, _ = self._reduce_memory(X)
        return X


    def _fit_ordinal(self, X:DataFrame) -> None:    
        self.ordinal_encoder = OrdinalEncoder(
            categories=self.ordinal_categories,
            encoded_missing_value=np.nan,
            handle_unknown='use_encoded_value',
            unknown_value=np.nan
        )
        self.ordinal_encoder.fit(X[self.ordinal_columns])
    
    
    def _fit_one_hot(self, X:DataFrame) -> None:
        self.one_hot_encoder = OneHotEncoder(sparse_output=False)
        self.one_hot_encoder.fit(X[self.one_hot_columns])
    
    
    def _transform_ordinal(self, X:DataFrame) -> DataFrame:
        encoded_values = self.ordinal_encoder.transform(X[self.ordinal_columns])
        X[self.ordinal_columns] = DataFrame(
            encoded_values,
            columns=self.ordinal_columns,
            index=X.index
        )
        
        return X
    

    def _transform_one_hot(self, X:DataFrame) -> DataFrame:
        encoded_values: np.ndarray = self.one_hot_encoder.transform(X[self.one_hot_columns]) # type: ignore because OneHotEncoder(sparse_output=False)
        X.drop(self.one_hot_columns, axis=1, inplace=True) 
        one_hot_new_cols = self.one_hot_encoder.get_feature_names_out(self.one_hot_columns)
        X[one_hot_new_cols] = DataFrame(
            encoded_values,
            columns=one_hot_new_cols,
            index=X.index
        )
        return X


    def _polish_range(self, series:Series , down_range=None , up_range=None) -> Series:
                
        if down_range is not None:
            series = series.where(series >= down_range)
        if up_range is not None:
            series = series.where(series <= up_range)

        return series 
    
    
    def _range_calibration(self, X:DataFrame, y:DataFrame|None=None) -> tuple[DataFrame, DataFrame|None]:
        for col, (low, high ,_) in RANGES_TYPES.items():
            
            if col in X.columns:
                X[col] = self._polish_range(X[col], low, high)
                
            elif ((y is not None) and (col in y.columns)):
                y[col] = self._polish_range(y[col], low, high)
        
        return X, y


    def _fit_handle_nan(self, X:DataFrame) -> None: 
        self.imputer = SimpleImputer(strategy='median')
        self.imputer.fit(X)

        
    def _transform_handle_nan(self, X:DataFrame , y:DataFrame|None=None) -> tuple[DataFrame , DataFrame|None]:
        X = DataFrame(
            self.imputer.transform(X),  # type: ignore
            columns=X.columns,
            index=X.index
        )  
        if y is not None:
            y = y.dropna(axis=0)
            
        return X , y
    

    def _reduce_memory(self, X:DataFrame, y:DataFrame|None=None) -> tuple[DataFrame , DataFrame|None]:
        
        for col, (_, _,dtype) in RANGES_TYPES.items():
            if col in X.columns:
                X[col] = X[col].astype(dtype)
                
            elif (y is not None) and (col in y.columns):
                y = y.copy()
                y[col] = y[col].astype(dtype)
                
        return X, y


    def _align_on_index(self, df1:DataFrame, df2:DataFrame|None=None) -> tuple[DataFrame, DataFrame|None]:
        df1 = df1.copy()
        if df2 is not None:
            df2 = df2.copy()
            return df1.align(df2, join="inner", axis=0)
        return df1 ,None

