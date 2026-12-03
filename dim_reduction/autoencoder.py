from time import time

import keras
import numpy as np

# import matplotlib.pyplot as plt
from dataset_loader import load_dataset

n = 1000
filename = "breast_cancer_dataset/cancer"
dimension = 30

t0 = time()
(y, x) = load_dataset(n, f"{filename}_full.csv", dimension)
t1 = time()
print(f"Loaded dataset, took {t1 - t0} s")

# Normalize the data
for i in range(dimension):
    x[:, i] = x[:, i].astype("float32") / np.max(x[:, i])

encoding_dim = 3

layers = []

# Main model definition
input_img = keras.Input(shape=(dimension,))
layers.append(input_img)
encoded = keras.layers.Dense(32, activation="sigmoid")(input_img)
layers.append(encoded)
encoded = keras.layers.Dense(8, activation="sigmoid")(encoded)
layers.append(encoded)
encoded = keras.layers.Dense(encoding_dim, activation="sigmoid")(encoded)
layers.append(encoded)

decoded = keras.layers.Dense(8, activation="sigmoid")(encoded)
layers.append(decoded)
decoded = keras.layers.Dense(32, activation="sigmoid")(decoded)
layers.append(decoded)
decoded = keras.layers.Dense(dimension, activation="sigmoid")(decoded)
layers.append(decoded)

autoencoder = keras.Model(input_img, decoded)

print(len(layers))
print(len(autoencoder.layers))

encoder = keras.Model(input_img, encoded)

autoencoder.compile(optimizer="adam", loss="mse")

autoencoder.fit(
    x,
    x,
    epochs=1000,
    batch_size=128,
    shuffle=True,
)

X_embed = encoder.predict(x[:n])

t = np.linspace(1, len(X_embed[0]), len(X_embed[0]))

with open(f"{filename}_autoencoder_{encoding_dim}.csv", "w") as f:
    f.write(f"label,{','.join(str(t[j]) for j in range(len(t)))}\n")
    f.writelines(
        f"{y[i]},{','.join([str(X_embed[i][j]) for j in range(len(X_embed[i]))])}\n"
        for i in range(len(y))
    )
