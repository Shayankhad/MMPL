from pathlib import Path
from src.data.load_data import load_data
from src.data.make_dataset import make_dataset

def main():
    load_data()
    make_dataset()

if __name__ == "__main__":
    main()
