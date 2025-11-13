# split_dataset.py
import numpy as np

# ODE: x''(t) + x'(t) + x(t) = f(t),  x(0)=0,  x'(0)=0

def split_dataset(
    path_in="deep_operator_dataset.npz",
    path_out="deep_operator_dataset_splits.npz",
    train_frac=0.7,
    val_frac=0.15,
    test_frac=0.15,
    seed=0,
):
    data = np.load(path_in)
    t = data["t"]
    F = data["F"]
    X = data["X"]

    N = F.shape[0]
    rng = np.random.default_rng(seed)
    idx = np.arange(N)
    rng.shuffle(idx)

    n_train = int(train_frac * N)
    n_val = int(val_frac * N)

    train_idx = idx[:n_train]
    val_idx = idx[n_train:n_train + n_val]
    test_idx = idx[n_train + n_val:]

    F_train, X_train = F[train_idx], X[train_idx]
    F_val,   X_val   = F[val_idx],   X[val_idx]
    F_test,  X_test  = F[test_idx],  X[test_idx]

    np.savez(
        path_out,
        t=t,
        F_train=F_train, X_train=X_train,
        F_val=F_val,     X_val=X_val,
        F_test=F_test,   X_test=X_test,
    )
    print("Saved splits to", path_out)


if __name__ == "__main__":
    split_dataset()
