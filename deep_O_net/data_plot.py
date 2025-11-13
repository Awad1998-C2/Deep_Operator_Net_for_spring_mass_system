import numpy as np
import matplotlib.pyplot as plt

# ODE: x''(t) + x'(t) + x(t) = f(t),   x(0) = 0,   x'(0) = 0

def plot_dataset(npz_path="deep_operator_dataset.npz", n_to_plot=5):
    """
    Load training data from an .npz file and plot up to n_to_plot samples.
    For each sample i, it plots:
        - f_i(t) on top
        - x_i(t) below
    """
    data = np.load(npz_path)
    t = data["t"]
    F = data["F"]
    X = data["X"]

    n_to_plot = min(n_to_plot, F.shape[0])

    for i in range(n_to_plot):
        fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(6, 4))

        ax1.plot(t, F[i])
        ax1.set_ylabel("f(t)")
        ax1.set_title(f"Sample {i}")

        ax2.plot(t, X[i])
        ax2.set_ylabel("x(t)")
        ax2.set_xlabel("t")

        plt.tight_layout()
        plt.show()


plot_dataset()