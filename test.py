from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.preprocessing import OneHotEncoder
import pandas as pd
import numpy as np
from pandas import DataFrame
from scipy import sparse
df_train = pd.read_parquet("df_train.parquet", engine='pyarrow')

df_train.loc[df_train['coffee_cups_per_day'] >= 10, 'coffee_cups_per_day'] = np.nan
df_train.loc[df_train['hours_studied_last_week'] >= 100 , 'hours_studied_last_week'] = np.nan
string_cols = df_train.select_dtypes(exclude="number").columns
df_train[string_cols] = df_train[string_cols].apply(lambda x: x.str.lower())
df_numerical = df_train.select_dtypes(include='number')

imputer = SimpleImputer(strategy='median')
imputer.fit(df_numerical)
df_numerical = DataFrame(
    np.array(imputer.transform(df_numerical)),
    columns=df_numerical.columns,
    index=df_train.index
)
df_train.loc[: , df_numerical.columns] = df_numerical
