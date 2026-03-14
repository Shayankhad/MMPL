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
}


df_train = pd.read_parquet("df_train.parquet", engine='pyarrow')

def polish_range(series:Series , down_range=None , up_range=None) -> Series:
    series = series.copy()
    
    if down_range is not None:
        series.loc[series < down_range] = np.nan
    if up_range is not None:
        series.loc[series > up_range] = np.nan
    return series 


def string_prep(df:DataFrame) -> DataFrame:
    df = df.copy()
    df_string = df.select_dtypes(exclude='number').copy()
    df_string = df_string.apply(lambda s: s.str.lower())

    ordinal_encoder = OrdinalEncoder(
        categories=[['none', 'basic', 'strong']],
        encoded_missing_value=np.nan,
        handle_unknown='use_encoded_value',
        unknown_value=np.nan
    )
    
    X1 = ordinal_encoder.fit_transform(df_string[['ai_background']])
    df['ai_background'] = X1.ravel()

    df_string.drop('ai_background', axis=1, inplace=True)
    one_hot_encoder = OneHotEncoder(sparse_output=False)
    X2 = one_hot_encoder.fit_transform(df_string)
    df.drop(df_string.columns, axis=1, inplace=True) 
    one_hot_new_cols = one_hot_encoder.get_feature_names_out()
    
    df.loc[:, one_hot_new_cols] = DataFrame(
        X2,
        columns=one_hot_new_cols,
        index=df.index
    )
    return df


def range_calibration(df:DataFrame) -> DataFrame:
    df = df.copy()
    
    for col, (low, high ,_) in RANGES_TYPES.items():
        if col in df.columns:
            df[col] = polish_range(df[col], low, high)
    return df


def handele_nan(df:DataFrame) -> DataFrame:
    df_numerical = df.select_dtypes(include=['number']).copy()
    imputer = SimpleImputer(strategy='median')
    
    df_numerical = DataFrame(
        imputer.fit_transform(df_numerical),
        columns=df_numerical.columns,
        index=df.index
    )       
    
    df.loc[:, df_numerical.columns] = df_numerical
    return df


def reduce_memory1(df:DataFrame) -> DataFrame:
    df = df.copy()
    
    for col, (_, _,dtype) in RANGES_TYPES.items():
        df[col] = df[col].astype(dtype)
    return df


def reduce_memory(df: DataFrame) -> DataFrame:
    df = df.copy()
    for col in df.columns:
        col_data = df[col]
        if not pd.api.types.is_numeric_dtype(col_data):
            continue

        if pd.api.types.is_float_dtype(col_data):
            df[col] = pd.to_numeric(col_data, downcast="float")

        elif pd.api.types.is_integer_dtype(col_data):
            df[col] = pd.to_numeric(col_data, downcast="integer")
    return df


df_train = string_prep(df_train)
df_train = range_calibration(df_train)
df_train = handele_nan(df_train)
df_train = reduce_memory1(df_train)


# df_train.to_parquet("df_train.parquet", engine='pyarrow', compression='snappy')