import time
from src import load_data
from src import make_dataset
from src import preprocessing
from src import train
from src import test
from src import remove_all_parquet_files

def main():  
    remove_all_parquet_files()
    # load_data()
    # make_dataset()
    # preprocessing()
    # train()
    # test()

if __name__ == "__main__":
    start = time.perf_counter() 
    main()
    end = time.perf_counter()
    print(f"Took {end - start:.6f} seconds")
