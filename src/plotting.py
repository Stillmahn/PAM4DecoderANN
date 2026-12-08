import matplotlib.pyplot as plt
import numpy as np


def plot_signals(X, y, start=100, n_symbols=50, *, channel="LCD",
                 comparison=None):
    """Plot TX and RX traces, optionally beside a (channel, X, y) dataset."""
    datasets = [(channel, X, y)]
    if comparison is not None:
        datasets.append(comparison)

    fig, ax = plt.subplots(2, len(datasets), figsize=(12, 6),
                           sharex=True, squeeze=False)
    if comparison is not None:
        ax[1, 1].sharey(ax[1, 0])
    window = slice(start, start + n_symbols)

    for column, (name, windows, tx) in enumerate(datasets):
        rx = windows[:, windows.shape[1] // 2]
        n = range(len(tx))[window]
        levels = np.unique(tx)

        ax[0, column].step(n, tx[window], where="mid")
        ax[0, column].set_title(f"{name} Transmitted PAM4 Symbols")
        ax[0, column].set_ylabel("Amplitude")
        ax[0, column].set_yticks(levels,
                               labels=[f"{level:.3g}" for level in levels])
        ax[0, column].grid()

        ax[1, column].plot(n, rx[window], ".-")
        ax[1, column].set_title(f"{name} Received PAM4 Signal")
        ax[1, column].set_ylabel("Amplitude")
        ax[1, column].set_xlabel("Symbol Index")
        ax[1, column].grid()

    fig.tight_layout()
    plt.show()


def plot_distribution(X, y, *, channel="LCD", comparison=None):
    """Plot RX distributions, optionally beside a (channel, X, y) dataset."""
    datasets = [(channel, X, y)]
    if comparison is not None:
        datasets.append(comparison)

    fig, ax = plt.subplots(1, len(datasets), figsize=(10, 5),
                           sharex=True, sharey=True, squeeze=False)

    for axis, (name, windows, tx) in zip(ax[0], datasets):
        rx = windows[:, windows.shape[1] // 2]

        for level in np.unique(tx):
            samples = rx[tx == level]
            axis.hist(samples, bins=60, alpha=0.5,
                      density=True, label=f"TX = {level:.3g}")

        axis.set_xlabel("Received Amplitude")
        axis.set_ylabel("Probability Density")
        axis.set_title(f"{name} Received PAM4 Amplitude Distributions")
        axis.legend()
        axis.grid()

    fig.tight_layout()
    plt.show()
