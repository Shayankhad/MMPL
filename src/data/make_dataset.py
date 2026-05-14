from sklearn.model_selection import StratifiedShuffleSplit
import pandas as pd
from ..utils import load_config, save_parquet, read_parquet

def split_data(
    df:pd.DataFrame, 
    strat_column:str, 
    y_column_name:str, 
    stratified_split_bin:list, 
    test_size:float, 
    random_state:int,
    remove_nan:bool
) ->tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    
    df = df.copy()
    df.dropna(subset=[y_column_name], axis=0, inplace=True)
    if remove_nan:
        df.dropna(inplace=True)
    strat_column_cat = f"{strat_column}_cat"
    
    while strat_column_cat in df.columns:
        strat_column_cat += '_cat'
        
    strat_labels = list(range(1, len(stratified_split_bin)))
    df[strat_column_cat] = pd.cut(
        df[strat_column],
        bins=stratified_split_bin,
        labels=strat_labels,
        include_lowest=True
    )

    split = StratifiedShuffleSplit(
        n_splits=1, 
        test_size=test_size, 
        random_state=random_state
    )

    for train_index, test_index in split.split(df, df[strat_column_cat]):
        df_train = df.iloc[train_index]
        df_test = df.iloc[test_index]

    df_train = df_train.drop(columns=[strat_column_cat])
    df_test = df_test.drop(columns=[strat_column_cat])
    
    y_train = df_train[[y_column_name]]
    x_train = df_train.drop(y_column_name, axis=1)
    y_test = df_test[[y_column_name]]
    x_test = df_test.drop(y_column_name, axis=1)
    return x_train, y_train, x_test, y_test
