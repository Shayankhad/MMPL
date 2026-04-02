from src import load_data
from src import make_dataset
from src import preprocessing
from src import load_config, save_parquet, read_parquet, save_joblib, load_joblib



def main():
    load_data()
    make_dataset()
    preprocessing()
    pass


if __name__ == "__main__":
    main()
    