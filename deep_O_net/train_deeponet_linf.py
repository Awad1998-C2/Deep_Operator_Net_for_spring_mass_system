import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # force CPU, avoids cuInit error 303
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2" # silence INFO/most WARNING logs


# train_deeponet_linf.py
import numpy as np
import tensorflow as tf

# ODE: x''(t) + x'(t) + x(t) = f(t),  with x(0)=0,  x'(0)=0

# -----------------------------
# Config (tune these easily)
# -----------------------------
CONFIG = {
    "data_path": "deep_operator_dataset_splits.npz",
    "M_sensors": 64,           # number of sensor points of f(t)
    "p": 64,                   # latent size for inner product
    "branch_layers": [128,128],
    "trunk_layers":  [128,128],
    "activation": "tanh",
    "lr": 1e-3,
    "epochs": 80,
    "batch_size": 8192,        # training batch size (pairs)
    "es_patience": 10,
    "pred_sample_batch": 32,   # prediction chunk size (# of samples at a time)
    "seed": 0,
}


# -----------------------------
# Utils: make training pairs
# -----------------------------
def make_pairs(F_samples, X_samples, t, sensor_idx):
    """
    Build (branch_input, trunk_input) -> target pairs for DeepONet.
      - branch_input: f evaluated at sensor points (M_sensors)
      - trunk_input: single coordinate t_j
      - target: x(t_j)
    Returns arrays sized (N_s * N_t, ...)
    """
    F_samples = F_samples.astype(np.float32)
    X_samples = X_samples.astype(np.float32)
    t = t.astype(np.float32)

    N_s, N_t = X_samples.shape
    sensors = F_samples[:, sensor_idx]              # (N_s, M)
    branch = np.repeat(sensors, N_t, axis=0)        # (N_s*N_t, M)
    trunk = np.tile(t, N_s).reshape(-1, 1)          # (N_s*N_t, 1)
    y = X_samples.reshape(-1, 1)                    # (N_s*N_t, 1)

    return branch, trunk, y


# -----------------------------
# DeepONet model
# -----------------------------
def build_deeponet(M_sensors, p=64, branch_layers=(128,128), trunk_layers=(128,128), activation="tanh", lr=1e-3):
    # Branch net
    branch_in = tf.keras.Input(shape=(M_sensors,), name="branch_input")
    B = branch_in
    for units in branch_layers:
        B = tf.keras.layers.Dense(units, activation=activation)(B)
    B = tf.keras.layers.Dense(p, activation=None)(B)

    # Trunk net
    trunk_in = tf.keras.Input(shape=(1,), name="trunk_input")
    T = trunk_in
    for units in trunk_layers:
        T = tf.keras.layers.Dense(units, activation=activation)(T)
    T = tf.keras.layers.Dense(p, activation=None)(T)

    # inner product
    out = tf.keras.layers.Dot(axes=1)([B, T])
    out = tf.keras.layers.Reshape((1,))(out)

    model = tf.keras.Model(inputs=[branch_in, trunk_in], outputs=out)
    model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="mse", metrics=["mae"])
    return model


# -----------------------------
# Predict full curves x_hat(t) for a set of samples (batched)
# -----------------------------
def predict_curves(model, F_samples, t, sensor_idx, sample_batch=32, pred_batch_size=4096):
    """
    Returns predictions of shape (N_s, N_t)
    """
    F_samples = F_samples.astype(np.float32)
    t = t.astype(np.float32).reshape(-1, 1)

    N_s, N_t = F_samples.shape[0], t.shape[0]
    M = len(sensor_idx)
    preds = np.empty((N_s, N_t), dtype=np.float32)

    sensors = F_samples[:, sensor_idx]  # (N_s, M)

    for i in range(0, N_s, sample_batch):
        bs = min(sample_batch, N_s - i)
        sens_chunk = sensors[i:i+bs]  # (bs, M)

        # build big batch for this chunk: repeat each f-sensor row across all t
        branch = np.repeat(sens_chunk, N_t, axis=0)      # (bs*N_t, M)
        trunk  = np.tile(t, (bs, 1))                     # (bs*N_t, 1)

        yhat = model.predict([branch, trunk], batch_size=pred_batch_size, verbose=0)
        preds[i:i+bs] = yhat.reshape(bs, N_t)

    return preds


# -----------------------------
# L-infinity error (per-sample and aggregates)
# -----------------------------
def linf_errors(model, F_samples, X_samples, t, sensor_idx, sample_batch=32):
    """
    Computes per-sample L∞ absolute error:
       e_i = max_j |x_i(t_j) - xhat_i(t_j)|
    Returns (errors_vector, summary_dict)
    """
    X_samples = X_samples.astype(np.float32)
    preds = predict_curves(model, F_samples, t, sensor_idx, sample_batch=sample_batch)

    err_vec = np.max(np.abs(preds - X_samples), axis=1)  # (N_s,)
    summary = {
        "mean": float(np.mean(err_vec)),
        "median": float(np.median(err_vec)),
        "max": float(np.max(err_vec)),
        "min": float(np.min(err_vec)),
    }
    return err_vec, summary


# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    # Reproducibility
    np.random.seed(CONFIG["seed"])
    tf.keras.utils.set_random_seed(CONFIG["seed"])

    # Load splits
    D = np.load(CONFIG["data_path"])
    t = D["t"]
    F_train, X_train = D["F_train"], D["X_train"]
    F_val,   X_val   = D["F_val"],   D["X_val"]
    F_test,  X_test  = D["F_test"],  D["X_test"]

    N_t = t.shape[0]
    sensor_idx = np.linspace(0, N_t-1, CONFIG["M_sensors"], dtype=int)

    # Build training pairs
    branch_train, trunk_train, y_train = make_pairs(F_train, X_train, t, sensor_idx)
    branch_val,   trunk_val,   y_val   = make_pairs(F_val,   X_val,   t, sensor_idx)

    print("Train pairs:", branch_train.shape, y_train.shape)
    print("Val   pairs:", branch_val.shape,   y_val.shape)

    # Model
    model = build_deeponet(
        M_sensors=CONFIG["M_sensors"],
        p=CONFIG["p"],
        branch_layers=tuple(CONFIG["branch_layers"]),
        trunk_layers=tuple(CONFIG["trunk_layers"]),
        activation=CONFIG["activation"],
        lr=CONFIG["lr"],
    )
    model.summary()

    # Callbacks: early stopping + best weights
    es = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=CONFIG["es_patience"], restore_best_weights=True
    )

    # Train
    history = model.fit(
        [branch_train, trunk_train], y_train,
        validation_data=([branch_val, trunk_val], y_val),
        epochs=CONFIG["epochs"],
        batch_size=CONFIG["batch_size"],
        callbacks=[es],
        verbose=1,
    )

    # Save (optional)
    model.save("deeponet_model.keras") 
    print("Saved model to deeponet_model")

    # -------- L-infinity errors --------
    # Training L∞
    train_errs, train_sum = linf_errors(
        model, F_train, X_train, t, sensor_idx, sample_batch=CONFIG["pred_sample_batch"]
    )
    print("\nTraining L∞ error summary (|x - x̂|):", train_sum)

    # Validation L∞
    val_errs, val_sum = linf_errors(
        model, F_val, X_val, t, sensor_idx, sample_batch=CONFIG["pred_sample_batch"]
    )
    print("Validation L∞ error summary (|x - x̂|):", val_sum)

    # Test L∞
    test_errs, test_sum = linf_errors(
        model, F_test, X_test, t, sensor_idx, sample_batch=CONFIG["pred_sample_batch"]
    )
    print("Test L∞ error summary (|x - x̂|):", test_sum)

    # If you want to see the worst-case examples:
    worst_train_idx = int(np.argmax(train_errs))
    worst_val_idx   = int(np.argmax(val_errs))
    worst_test_idx  = int(np.argmax(test_errs))
    print(f"\nWorst train sample idx: {worst_train_idx}, L∞={train_errs[worst_train_idx]:.4e}")
    print(f"Worst val   sample idx: {worst_val_idx},   L∞={val_errs[worst_val_idx]:.4e}")
    print(f"Worst test  sample idx: {worst_test_idx},  L∞={test_errs[worst_test_idx]:.4e}")

ckpt = tf.keras.callbacks.ModelCheckpoint(
    "deeponet_best.keras", monitor="val_loss", save_best_only=True
)
...
history = model.fit(callbacks=[es, ckpt])
