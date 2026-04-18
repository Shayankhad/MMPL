
import time

start = time.perf_counter()

# your code here
for i in range(1000000):
    pass

end = time.perf_counter()
print(f"Took {end - start:.6f} seconds")

# For timing a function:

import time

def my_function():
    total = sum(range(1000000))
    return total

start = time.perf_counter()
result = my_function()
elapsed = time.perf_counter() - start

print(f"my_function took {elapsed:.6f} seconds")

# If you want more accurate benchmarking for small snippets, use timeit:

import timeit

duration = timeit.timeit("sum(range(1000000))", number=10)
print(f"Average per run: {duration / 10:.6f} seconds")

# Logging

# Basic logging setup:

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logging.debug("This is a debug message")
logging.info("Program started")
logging.warning("Something might be wrong")
logging.error("Something failed")

# Example inside code:

import logging
import time

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

def my_function():
    logging.info("my_function started")
    start = time.perf_counter()

    total = sum(range(1000000))

    elapsed = time.perf_counter() - start
    logging.info(f"my_function finished in {elapsed:.6f} seconds")
    return total

my_function()