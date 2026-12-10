"""DISCLAIMER: ALL PLOTTING DONE BY CHATGPT"""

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

def plot_ffe_weights(weights):

    n_taps = len(weights)
    n = range(-(n_taps // 2), n_taps // 2 + 1)

    plt.figure(figsize=(8, 4))
    plt.stem(n, weights.detach().cpu().numpy())
    plt.xlabel("Tap Index")
    plt.ylabel("Weight")
    plt.title("FFE Tap Coefficients")
    plt.grid()
    plt.tight_layout()
    plt.show()

def plot_equalized(X, y, y_pred, start=100, n_symbols=50):

    end = start + n_symbols
    n = range(start, end)

    # Extract the centre sample before equalization
    rx = X[:, X.shape[1] // 2]

    plt.figure(figsize=(14, 5))

    # Original transmitted symbols
    plt.step(n, y[start:end], where="mid", color="black", label="Transmitted")

    # Received signal before equalization
    plt.plot(n, rx[start:end], ".--", color="red", alpha=0.6,label="Before FFE")

    # Received signal after equalization
    plt.plot(n, y_pred[start:end], "o-", color="blue", markersize=3, label="After FFE")

    plt.xlabel("Symbol Index")
    plt.ylabel("Normalized Amplitude")
    plt.title("PAM4 Signal Before and After FFE Equalization")
    # Calculate decision thresholds from PAM4 alphabet
    levels = y.unique().sort().values
    thresholds = (levels[:-1] + levels[1:]) / 2

    for threshold in thresholds:
        plt.axhline(
            y=threshold.item(),
            color="gray",
            linestyle="--",
            linewidth=1,
            alpha=0.8
        )
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

def plot_learning_curve(train_history, val_history):

    epochs = range(1, len(train_history) + 1)
    plt.figure(figsize=(10, 5))
    plt.semilogy(epochs, train_history, label="Training MSE")
    plt.semilogy(epochs, val_history, label="Validation MSE")
    plt.axhline(0.16111022, linestyle="--", color="black", label="9-tap FFE baseline")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title("MLP Training and Validation Error")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

def plot_normalization_comparison(
        train_raw, val_raw,
        train_norm, val_norm,
        ffe_mse):

    epochs = range(1, len(train_raw) + 1)

    plt.figure(figsize=(10, 6))

    plt.semilogy(epochs, train_raw,
                 color="red", linestyle="--",
                 label="Raw - Training")

    plt.semilogy(epochs, val_raw,
                 color="red",
                 label="Raw - Validation")

    plt.semilogy(epochs, train_norm,
                 color="blue", linestyle="--",
                 label="Normalized - Training")

    plt.semilogy(epochs, val_norm,
                 color="blue",
                 label="Normalized - Validation")

    plt.axhline(ffe_mse, color="black",
                linestyle=":",
                label="9-tap FFE")

    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title("Effect of Input Normalization on MLP Training")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

def plot_ber_comparison(ber_raw, ber_norm, ffe_ber):

    epochs = range(1, len(ber_raw) + 1)

    plt.figure(figsize=(10, 6))

    plt.plot(epochs, ber_raw,
             color="red",
             label="Raw MLP")

    plt.plot(epochs, ber_norm,
             color="blue",
             label="Normalized MLP")

    plt.axhline(ffe_ber,
                color="black",
                linestyle=":",
                label="9-tap FFE")

    plt.xlabel("Epoch")
    plt.ylabel("Validation BER")
    plt.title("Bit Error Rate During MLP Training")

    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()