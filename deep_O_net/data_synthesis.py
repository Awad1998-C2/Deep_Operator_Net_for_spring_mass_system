import numpy as np

# ODE: x''(t) + x'(t) + x(t) = f(t),   x(0) = 0,   x'(0) = 0

def ode_response(t, f):
    """
    Compute x(t) from f(t) for the system above
    using discrete convolution with the impulse response.
    """
    dt = t[1] - t[0]
    g = (2.0 / np.sqrt(3.0)) * np.exp(-t / 2.0) * np.sin(np.sqrt(3.0) * t / 2.0)
    x = np.convolve(f, g)[:len(t)] * dt
    return x

def random_signal(t):
    """
    Generate a random excitation f(t) with diverse shapes:
    mixtures of sinusoids, exponentials, Gaussians, and steps.
    """
    kind = np.random.randint(4)
    T = t[-1] - t[0]

    if kind == 0:
        # Random Fourier-like combination
        f = np.zeros_like(t)
        for _ in range(np.random.randint(1, 4)):
            a = np.random.uniform(-2, 2)
            w = np.random.uniform(0.1, 3.0)
            phi = np.random.uniform(0, 2 * np.pi)
            f += a * np.sin(w * t + phi)
    elif kind == 1:
        # Exponential (decaying or mildly growing)
        a = np.random.uniform(-2, 2)
        b = np.random.uniform(-1.0, 0.5)
        f = a * np.exp(b * t)
    elif kind == 2:
        # Gaussian bump
        a = np.random.uniform(-2, 2)
        c = np.random.uniform(t[0], t[-1])
        sigma = np.random.uniform(0.1 * T, 0.4 * T)
        f = a * np.exp(-0.5 * ((t - c) / sigma) ** 2)
    else:
        # Piecewise constant steps
        f = np.zeros_like(t)
        n_steps = np.random.randint(2, 6)
        split_points = np.sort(np.random.choice(len(t), n_steps - 1, replace=False))
        prev = 0
        for sp in list(split_points) + [len(t)]:
            amp = np.random.uniform(-2, 2)
            f[prev:sp] = amp
            prev = sp

    return f

if __name__ == "__main__":
    np.random.seed(0)

    # Time grid
    T_final = 10.0
    N_t = 1000
    t = np.linspace(0.0, T_final, N_t)

    # Dataset parameters
    N_samples = 1000

    F = np.zeros((N_samples, N_t))
    X = np.zeros((N_samples, N_t))

    for i in range(N_samples):
        f = random_signal(t)
        x = ode_response(t, f)
        F[i] = f
        X[i] = x

    # Save for DeepONet-style training
    # t: (N_t,), F: (N_samples, N_t), X: (N_samples, N_t)
    np.savez("deep_operator_dataset.npz", t=t, F=F, X=X)
