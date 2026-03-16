from pathlib import Path
from src.data.load_data import load_data
from src.data.make_dataset import make_dataset
from src.utils import load_config, get_project_root, save_parquet, read_parquet


def main():
    load_data()
    make_dataset()

if __name__ == "__main__":
    main()
