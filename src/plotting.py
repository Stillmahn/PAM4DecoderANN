"""DISCLAIMER: ALL PLOTTING DONE BY CHATGPT"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator, StrMethodFormatter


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


_HIDDEN_NEURON_COLORS = (
    "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"
)


def plot_hidden_neuron_comparison(results, ffe, output_dir, ber_resolution):
    """Save validation metrics at the selected checkpoint for each MLP."""
    widths = [result["hidden_neurons"] for result in results]
    parameters = [result["trainable_parameters"] for result in results]
    baseline_label = f"{ffe['weight_multiplications']}-tap FFE"

    for metric, label, x_key, filename in (
        ("validation_ber", "Validation BER", "hidden_neurons",
         "validation_ber_vs_hidden_neurons.png"),
        ("validation_mse", "Validation MSE", "hidden_neurons",
         "validation_mse_vs_hidden_neurons.png"),
        ("validation_ser", "Validation SER", "hidden_neurons",
         "validation_ser_vs_hidden_neurons.png"),
        ("validation_ber", "Validation BER", "trainable_parameters",
         "validation_ber_vs_parameters.png"),
    ):
        fig, ax = plt.subplots(figsize=(7.2, 4.4), layout="constrained")
        x = widths if x_key == "hidden_neurons" else parameters
        values = [result[metric] for result in results]
        ax.plot(x, values, color="0.55", linewidth=1.2,
                label="Selected MLP checkpoints")
        for index, (position, value) in enumerate(zip(x, values)):
            color = _HIDDEN_NEURON_COLORS[index % len(_HIDDEN_NEURON_COLORS)]
            ax.scatter(position, value, color=color, edgecolor="white",
                       s=52, zorder=3, clip_on=False)

        if x_key == "trainable_parameters":
            x_label = "Trainable Parameters"
            ffe_parameters = ffe["trainable_parameters"]
            parameter_ticks = sorted(set([ffe_parameters] + parameters))
            ax.set_xscale("log")
            ax.set_xticks(parameter_ticks,
                          labels=[str(count) for count in parameter_ticks])
            ax.scatter(ffe_parameters, ffe[metric], marker="s",
                       color="black", label=baseline_label, zorder=3, clip_on=False)
        else:
            x_label = "Hidden Neurons"
            ax.set_xscale("log", base=2)
            ax.set_xticks(widths, labels=[str(width) for width in widths])
            if metric != "validation_ser":
                ax.axhline(ffe[metric], linestyle="--", color="black",
                           linewidth=1.2, label=baseline_label)

        if metric == "validation_ber":
            if min(*values, ffe[metric]) > 0:
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 3, 5, 7)))
                ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.2g}"))
            else:
                ax.set_yscale("symlog", linthresh=ber_resolution)
                ax.set_ylim(bottom=0)
        ax.set_xlabel(x_label)
        ax.set_ylabel(label)
        ax.set_title(f"{label} vs. {x_label}")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend()
        fig.savefig(output_dir / filename, dpi=300)


def plot_hidden_neuron_histories(results, histories, ffe, output_dir,
                                 ber_resolution):
    """Save MSE and BER histories with the selected epochs marked."""
    columns = min(3, len(results))
    rows = (len(results) + columns - 1) // columns
    fig_mse, mse_axes = plt.subplots(rows, columns, figsize=(4 * columns, 3 * rows),
                                    sharex=True, sharey=True, squeeze=False,
                                    layout="constrained")
    fig_ber, ber_axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True,
                                    layout="constrained")
    selected_ber = [ffe["validation_ber"]]

    for index, result in enumerate(results):
        width = result["hidden_neurons"]
        color = _HIDDEN_NEURON_COLORS[index % len(_HIDDEN_NEURON_COLORS)]
        train_mse, val_mse, val_ber = histories[width]
        epochs = range(1, len(train_mse) + 1)
        epoch = result["selected_epoch"]
        selected_ber.append(val_ber[epoch - 1])

        ax = mse_axes.flat[index]
        ax.semilogy(epochs, train_mse, "--", color=color, label="Training")
        ax.semilogy(epochs, val_mse, color=color, label="Validation")
        ax.scatter(epoch, val_mse[epoch - 1], marker="D", color=color,
                   edgecolor="white", zorder=4, label="Selected checkpoint")
        ax.set_title(f"{width} Hidden Neurons")
        ax.grid(True, linestyle=":", alpha=0.6)

        for ax in ber_axes:
            ax.plot(epochs, val_ber, color=color, linewidth=1.4,
                    label=f"{width} hidden")
            ax.scatter(epoch, val_ber[epoch - 1], marker="D", color=color,
                       edgecolor="white", zorder=4, clip_on=False)

    for ax in list(mse_axes.flat)[len(results):]:
        ax.remove()
    for ax in mse_axes[-1, :]:
        ax.set_xlabel("Epoch")
    fig_mse.suptitle("MLP Training and Validation MSE by Architecture")
    fig_mse.supylabel("MSE")
    handles, labels = mse_axes[0, 0].get_legend_handles_labels()
    fig_mse.legend(handles, labels, loc="outside lower center", ncols=3)
    fig_mse.savefig(output_dir / "mse_vs_epoch.png", dpi=300)

    overview, detail = ber_axes
    for ax in ber_axes:
        ax.axhline(ffe["validation_ber"], linestyle="--", color="black",
                   linewidth=1.2, label=f"{ffe['weight_multiplications']}-tap FFE")
        ax.set_xlabel("Epoch")
        ax.grid(True, linestyle=":", alpha=0.6)
    overview.set_yscale("symlog", linthresh=ber_resolution)
    overview.set_ylim(bottom=max(0, overview.get_ylim()[0]))
    overview.set_title("Full BER Range")
    detail.set_title("Checkpoint BER Range")
    padding = max(ber_resolution, 0.12 * (max(selected_ber) - min(selected_ber)))
    detail.set_ylim(max(0, min(selected_ber) - padding), max(selected_ber) + padding)
    overview.scatter([], [], marker="D", color="0.4", edgecolor="white",
                     label="Selected checkpoint")
    fig_ber.suptitle("Validation BER During MLP Training")
    fig_ber.supylabel("Validation BER")
    handles, labels = overview.get_legend_handles_labels()
    fig_ber.legend(handles, labels, loc="outside lower center", ncols=4)
    fig_ber.savefig(output_dir / "validation_ber_vs_epoch.png", dpi=300)
