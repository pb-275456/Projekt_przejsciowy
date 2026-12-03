from time import time

import numpy as np
from sklearn.manifold import TSNE

from dataset_loader import load_dataset

n = 1000
perplexity = 30

t0 = time()

data = "breast_cancer_dataset/cancer"
dimension = 30
embed_dim = 3

(y, x) = load_dataset(n, f"{data}_full.csv", dimension)

t1 = time()

print(f"Loaded dataset, took {t1 - t0} s, n = {n}")

t0 = time()

# Normalize the data
for i in range(dimension):
    x[:, i] = x[:, i].astype("float32") / np.max(x[:, i])


X_embed = (
    TSNE(
        n_components=embed_dim,
        learning_rate="auto",
        init="random",
        perplexity=perplexity,
        method="exact",
        verbose=True,
    )
    .fit_transform(x)
    .T
)

t1 = time()

print(f"tSNE done, took {t1 - t0} s, n = {n}, perplexity = {perplexity}")


t = np.linspace(1, len(X_embed[:, 0]), len(X_embed[:, 0]))

with open(f"{data}_tsne_{embed_dim}.csv", "w") as f:
    f.write(f"label,{','.join(str(t[j]) for j in range(len(t)))}\n")
    f.writelines(
        f"{y[i]},{','.join([str(X_embed[j][i]) for j in range(len(X_embed[:, i]))])}\n"
        for i in range(len(y))
    )
