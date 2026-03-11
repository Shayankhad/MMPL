from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.preprocessing import OneHotEncoder
import pandas as pd
import numpy as np
from pandas import DataFrame
from scipy import sparse
df_string = pd.read_parquet("df_string.parquet", engine='pyarrow')

ordinal_encoder1 = OrdinalEncoder(
    categories=[['none', 'basic', 'strong']],
    encoded_missing_value=np.nan,
    handle_unknown='use_encoded_value',
    unknown_value=np.nan
)

df_string['ai_background'] = ordinal_encoder1.fit_transform(df_string[['ai_background']])

# df_string.to_parquet("df_string.parquet", engine='pyarrow', compression='snappy')         
 