import time
from src import (
    load_data,
    make_dataset,
    preprocessing,
    train,
    test,
    remove_all_parquet,
    remove_all_joblib
)


def main():  
    # remove_all_parquet()
    # remove_all_joblib()
    # load_data()
    # make_dataset()
    # preprocessing()
    # train()
    test()

if __name__ == "__main__":
    start = time.perf_counter() 
    main()
    end = time.perf_counter()
    print(f"Took {end - start:.6f} seconds")
