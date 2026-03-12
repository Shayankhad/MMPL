from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.preprocessing import OneHotEncoder
import pandas as pd
import numpy as np
from pandas import DataFrame
from scipy import sparse
df_string = pd.read_parquet("df_string.parquet", engine='pyarrow')


# ordinal
ordinal_encoder = OrdinalEncoder(
    categories=[['none', 'basic', 'strong']],
    encoded_missing_value=np.nan,
    handle_unknown='use_encoded_value',
    unknown_value=np.nan
)
X1 = ordinal_encoder.fit_transform(df_string[['ai_background']])

# one_hot 
df_string.drop('ai_background', axis=1, inplace=True)
one_hot_encoder = OneHotEncoder()
X2 = one_hot_encoder.fit_transform(df_string)



# df_string.to_parquet("df_string.parquet", engine='pyarrow', compression='snappy')         
 