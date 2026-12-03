import numpy as np


# This assumes first line is headers, first column is labels, data split by commas
def load_dataset(n, filename, dimension):
    with open(f"./{filename}", "r") as f:
        file = f.read().split("\n")[1:-1]

    size = min(len(file), n)

    y = np.empty(size, dtype=object)
    x = np.empty((size, dimension))

    for i in range(size):
        line = file[i].split(",")
        y[i] = line[0]
        x[i] = line[1:]

    return (y, x)
