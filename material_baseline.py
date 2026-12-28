import numpy as np

values = np.array([1, 3, 3, 5, 9, 0, -1, -3, -3, -5, -9, 0])

def load(name):
    d = np.load(f"{name}.npz")
    diff = d["x"][:, :12].sum(axis=(2, 3), dtype=float) @ values
    return diff, d["y"]

def predict(diff, a, b):
    return 1 / (1 + np.exp(-(a * diff + b)))

diff, y = load("train")
_, a, b = min((np.mean((predict(diff, a, b) - y) ** 2), a, b)
              for a in np.linspace(0, 2, 101)
              for b in np.linspace(-1, 1, 41))

diff, y = load("val")
print("material val loss:", round(float(np.mean((predict(diff, a, b) - y) ** 2)), 4))