from ..utils import load_config, save_parquet, read_parquet
from ..data.make_dataset import split_data

def make_dataset():
    df = read_parquet("df")
    config = load_config()
    strat_column = config['data']['strat_column']
    y_column_name = config['data']['y_column_name']
    stratified_split_bin = config['data']['stratified_split_bin']
    test_size = config['data']['test_size']
    random_state = config['data']['random_state']
    remove_nan = config['data']['remove_nan']
    
    x_train, y_train, x_test, y_test = split_data(
        df, 
        strat_column, 
        y_column_name, 
        stratified_split_bin,
        test_size,
        random_state,
        remove_nan
    )
    
    save_parquet(x_train, "x_train")
    save_parquet(y_train, "y_train")
    save_parquet(x_test, "x_test")
    save_parquet(y_test, "y_test")