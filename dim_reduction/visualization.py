import matplotlib.pyplot as plt
import numpy as np

from dataset_loader import load_dataset

n = 1000

path = "breast_cancer_dataset/cancer_autoencoder_3"

(y, x) = load_dataset(n, f"{path}.csv", 3)

classes = np.unique(y)
colors = np.zeros(len(y))

for i in range(len(y)):
    colors[i] = np.where(classes == y[i])[0][0]

# Create figure and 3D axis
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")

# Scatter plot with color mapping
sc = ax.scatter3D(x[:, 0], x[:, 1], x[:, 2], c=colors, cmap="PuOr")

handles, _ = sc.legend_elements()

legend = ax.legend(
    handles=handles, labels=["Benign", "Malignant"], loc="upper left", title="Classes"
)
ax.add_artist(legend)

plt.show()
