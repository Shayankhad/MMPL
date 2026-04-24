import time
from src import load_data
from src import make_dataset
from src import preprocessing
from src import train
from src import test

def main():  
    start = time.perf_counter()  
    load_data()
    make_dataset()
    preprocessing()
    # train()
    # test()
    end = time.perf_counter()
    print(f"Took {end - start:.6f} seconds")

if __name__ == "__main__":
    main()
