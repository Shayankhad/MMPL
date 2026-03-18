
# from pathlib import Path
# from src.data.load_data import load_data
# from src.data.make_dataset import make_dataset
from src.utils import save_parquet, read_parquet

X = read_parquet("x_train")
[print(X[col].value_counts()) for col in X.columns]
