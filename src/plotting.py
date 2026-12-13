"""DISCLAIMER: ALL PLOTTING DONE BY CHATGPT"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator, StrMethodFormatter
from src.metrics import decision_thresholds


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


_ACTIVATION_COLORS = {"tanh": "#0072B2", "sigmoid": "#D55E00", "relu": "#009E73"}


def plot_activation_curves(output_dir):
    """Plot the three candidate functions on the same input range."""
    z = np.linspace(-4, 4, 401)
    fig, ax = plt.subplots(figsize=(7.2, 4.4), layout="constrained")
    for activation, values in (
        ("Tanh", np.tanh(z)),
        ("Sigmoid", 1 / (1 + np.exp(-z))),
        ("ReLU", np.maximum(z, 0)),
    ):
        ax.plot(z, values, color=_ACTIVATION_COLORS[activation.lower()],
                label=activation)
    ax.set_xlabel("Hidden Pre-Activation")
    ax.set_ylabel("Activation Output")
    ax.set_title("Hidden-Layer Activation Functions")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.savefig(output_dir / "activation_curves.png", dpi=300)


def plot_activation_comparison(results, ffe, output_dir, ber_resolution):
    """Compare validation BER and MSE at the selected checkpoints."""
    for metric, label, filename in (
        ("validation_ber", "Validation BER", "validation_ber_vs_activation.png"),
        ("validation_mse", "Validation MSE", "validation_mse_vs_activation.png"),
    ):
        fig, ax = plt.subplots(figsize=(7.2, 4.4), layout="constrained")
        for index, result in enumerate(results):
            value = result[metric]
            color = _ACTIVATION_COLORS[result["activation"].lower()]
            ax.scatter(index, value, color=color, edgecolor="white",
                       s=70, zorder=3, clip_on=False)
            ax.annotate(f"{value:.4g}", (index, value), xytext=(0, 8),
                        textcoords="offset points", ha="center")
        ax.axhline(ffe[metric], linestyle="--", color="black", label=ffe["architecture"])
        ax.margins(x=0.18, y=0.15)
        if metric == "validation_ber":
            values = [result[metric] for result in results] + [ffe[metric]]
            if min(values) > 0:
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 3, 5, 7)))
                ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.2g}"))
                ax.tick_params(axis="y", which="minor", labelleft=False)
            else:
                ax.set_yscale("symlog", linthresh=ber_resolution)
                ax.set_ylim(bottom=0)
        ax.set_xticks(range(len(results)), labels=[row["activation"] for row in results])
        ax.set_xlabel("Hidden-Layer Activation")
        ax.set_ylabel(label)
        ax.set_title(f"{label} by Activation for the {results[0]['architecture']} MLP")
        ax.grid(True, axis="y", linestyle=":", alpha=0.6)
        ax.legend()
        fig.savefig(output_dir / filename, dpi=300)


def plot_activation_histories(results, histories, ffe, output_dir, ber_resolution):
    """Show full histories and mark each activation's selected epoch."""
    architecture = results[0]["architecture"]
    fig_mse, mse_axes = plt.subplots(
        1, len(results), figsize=(11, 4.2), sharex=True, sharey=True,
        squeeze=False, layout="constrained"
    )
    fig_ber, ber_axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    checkpoint_bers = []
    for axis, result in zip(mse_axes[0], results):
        activation = result["activation"]
        color = _ACTIVATION_COLORS[activation.lower()]
        train_mse, val_mse, val_ber = histories[activation]
        epochs = range(1, len(train_mse) + 1)
        epoch = result["selected_epoch"]
        checkpoint_bers.append(val_ber[epoch - 1])

        axis.semilogy(epochs, train_mse, "--", color=color, label="Training")
        axis.semilogy(epochs, val_mse, color=color, label="Validation")
        axis.scatter(epoch, val_mse[epoch - 1], color=color, marker="D",
                     edgecolor="white", zorder=4, label="Selected checkpoint")
        axis.set_title(activation)
        axis.set_xlabel("Epoch")
        axis.grid(True, linestyle=":", alpha=0.6)

        for ax in ber_axes:
            ax.plot(epochs, val_ber, color=color, label=activation)
            ax.scatter(epoch, val_ber[epoch - 1], color=color, marker="D",
                       edgecolor="white", zorder=4, clip_on=False)

    mse_axes[0, 0].set_ylabel("MSE")
    fig_mse.suptitle(f"{architecture} MLP Training and Validation MSE")
    handles, labels = mse_axes[0, 0].get_legend_handles_labels()
    fig_mse.legend(handles, labels, loc="outside lower center", ncols=3)
    fig_mse.savefig(output_dir / "mse_vs_epoch.png", dpi=300)

    overview, detail = ber_axes
    for ax in ber_axes:
        ax.axhline(ffe["validation_ber"], linestyle="--", color="black",
                   label=ffe["architecture"])
        ax.set_xlabel("Epoch")
        ax.grid(True, linestyle=":", alpha=0.6)
    if min(ffe["validation_ber"], min(checkpoint_bers)) > 0:
        overview.set_yscale("log")
    else:
        overview.set_yscale("symlog", linthresh=ber_resolution)
        overview.set_ylim(bottom=0)
    overview.set_title("Full BER Range")
    overview.set_ylabel("Validation BER")
    detail.set_title("Near Selected Checkpoints")
    low, high = min(checkpoint_bers), max(checkpoint_bers)
    padding = max(ber_resolution, 0.25 * high)
    detail.set_ylim(max(0, low - padding), high + padding)
    last_epoch = max(len(history[2]) for history in histories.values())
    last_checkpoint = max(result["selected_epoch"] for result in results)
    detail.set_xlim(0.5, min(last_epoch, 1.5 * last_checkpoint) + 0.5)
    overview.scatter([], [], color="0.4", marker="D", edgecolor="white",
                     label="Selected checkpoint")
    fig_ber.suptitle(f"{architecture} MLP Validation BER During Training")
    handles, labels = overview.get_legend_handles_labels()
    fig_ber.legend(handles, labels, loc="outside lower center", ncols=5)
    fig_ber.savefig(output_dir / "validation_ber_vs_epoch.png", dpi=300)


_WINDOW_EQUALIZER_COLORS = {"FFE": "#D55E00", "MLP": "#0072B2"}
_WINDOW_HISTORY_COLORS = (*_HIDDEN_NEURON_COLORS, "#332288")


def _set_window_rate_scale(axis, values, resolution):
    if min(values) > 0:
        axis.set_yscale("log")
    else:
        axis.set_yscale("symlog", linthresh=resolution)
        axis.set_ylim(bottom=0)


def plot_input_window_comparison(results, output_dir, ber_resolution):
    """Compare FFE and MLP validation metrics and multiplication counts."""
    mlps = [row for row in results if row["equalizer"] == "MLP"]
    widths = [row["input_samples"] for row in mlps]
    for metric, label, x_key, filename in (
        ("validation_ber", "Validation BER", "input_samples", "validation_ber_vs_window_size.png"),
        ("validation_mse", "Validation MSE", "input_samples", "validation_mse_vs_window_size.png"),
        ("validation_ser", "Validation SER", "input_samples", "validation_ser_vs_window_size.png"),
        ("validation_ber", "Validation BER", "weight_multiplications",
         "validation_ber_vs_multiplications.png"),
    ):
        fig, ax = plt.subplots(figsize=(7.6, 4.6), layout="constrained")
        for equalizer, color in _WINDOW_EQUALIZER_COLORS.items():
            rows = [row for row in results if row["equalizer"] == equalizer]
            ax.plot([row[x_key] for row in rows], [row[metric] for row in rows],
                    ".-", color=color, markersize=8, label=equalizer, clip_on=False)

        if x_key == "weight_multiplications":
            ax.set_xscale("log")
            x_label = "Weight Multiplications per Prediction"
        else:
            ax.set_xticks(widths)
            x_label = "Input Window Size (Samples)"
        if metric in ("validation_ber", "validation_ser"):
            resolution = ber_resolution if metric == "validation_ber" else 2 * ber_resolution
            _set_window_rate_scale(ax, [row[metric] for row in results], resolution)
        ax.set_xlabel(x_label)
        ax.set_ylabel(label)
        ax.set_title(f"LCD {label} vs. {x_label}")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend()
        fig.savefig(output_dir / filename, dpi=300)

    fig, ax = plt.subplots(figsize=(7.6, 4.6), layout="constrained")
    for row in mlps:
        width, reduction = row["input_samples"], row["ber_reduction_percent"]
        if reduction is None:
            ax.annotate("N/A", (width, 0), xytext=(0, 6),
                        textcoords="offset points", ha="center")
        else:
            ax.bar(width, reduction, width=1.15, color=_WINDOW_EQUALIZER_COLORS["MLP"])
    ax.axhline(0, color="0.35", linewidth=0.8)
    ax.set_xticks(widths)
    ax.set_xlim(min(widths) - 1, max(widths) + 1)
    ax.set_xlabel("Input Window Size (Samples)")
    ax.set_ylabel("BER Reduction (%)")
    ax.set_title("MLP Validation BER Reduction Relative to the Matched FFE")
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    fig.savefig(output_dir / "mlp_ber_reduction_vs_window_size.png", dpi=300)


def plot_input_window_histories(results, histories, output_dir, ber_resolution):
    """Plot MLP training histories and mark the selected least-BER checkpoints."""
    mlps = [row for row in results if row["equalizer"] == "MLP"]
    columns = min(4, len(mlps))
    rows = (len(mlps) + columns - 1) // columns
    fig_mse, mse_axes = plt.subplots(rows, columns, figsize=(3.25 * columns, 3 * rows),
                                    sharex=True, sharey=True, squeeze=False, layout="constrained")
    fig_ber, ber_axis = plt.subplots(figsize=(9, 5), layout="constrained")

    for index, row in enumerate(mlps):
        width = row["input_samples"]
        color = _WINDOW_HISTORY_COLORS[index % len(_WINDOW_HISTORY_COLORS)]
        train_mse, val_mse, val_ber = histories[width]
        epochs = range(1, len(train_mse) + 1)
        best = row["selected_epoch"]
        label = f"{width} Samples" if width != 1 else "1 Sample"

        ax = mse_axes.flat[index]
        ax.semilogy(epochs, train_mse, "--", color=color, label="Training")
        ax.semilogy(epochs, val_mse, color=color, label="Validation")
        ax.scatter(best, val_mse[best - 1], color=color, edgecolor="white",
                   marker="D", zorder=4, label="Selected checkpoint")
        ax.set_title(label)
        ax.label_outer()
        if index + columns >= len(mlps):
            ax.set_xlabel("Epoch")
            ax.tick_params(labelbottom=True)
        ax.grid(True, linestyle=":", alpha=0.6)

        ber_axis.plot(epochs, val_ber, color=color, label=label)
        ber_axis.scatter(best, val_ber[best - 1], color=color, edgecolor="white",
                         marker="D", zorder=4, clip_on=False)

    for ax in list(mse_axes.flat)[len(mlps):]:
        ax.remove()
    fig_mse.suptitle("MLP Training and Validation MSE by Input Window Size")
    fig_mse.supylabel("MSE")
    handles, labels = mse_axes[0, 0].get_legend_handles_labels()
    fig_mse.legend(handles, labels, loc="outside lower center", ncols=3)
    fig_mse.savefig(output_dir / "mse_vs_epoch.png", dpi=300)

    _set_window_rate_scale(ber_axis, [min(history[2]) for history in histories.values()],
                           ber_resolution)
    ber_axis.scatter([], [], color="0.35", marker="D", label="Selected checkpoint")
    ber_axis.set_xlabel("Epoch")
    ber_axis.set_ylabel("Validation BER")
    ber_axis.set_title("MLP Validation BER by Input Window Size")
    ber_axis.grid(True, linestyle=":", alpha=0.6)
    fig_ber.legend(*ber_axis.get_legend_handles_labels(), loc="outside lower center", ncols=4)
    fig_ber.savefig(output_dir / "validation_ber_vs_epoch.png", dpi=300)


def plot_equalized_window_distributions(
        predictions, targets, output_dir, *, column_titles=None,
        title="LCD Equalized Output Distributions by Input Window Size"):
    """Compare FFE and MLP output densities conditioned on the transmitted symbol."""
    targets = np.asarray(targets).reshape(-1)
    levels = (-3, -1, 1, 3)
    thresholds = (-2, 0, 2)
    masks = [targets == level for level in levels]
    series = [np.asarray(values).reshape(-1) for pair in predictions.values() for values in pair]
    bins = np.linspace(min(levels[0], *(values.min() for values in series)),
                       max(levels[-1], *(values.max() for values in series)), 101)
    fig, axes = plt.subplots(2, len(predictions), figsize=(11.4, 6), sharex=True,
                             sharey=True, squeeze=False, layout="constrained")
    for column, (width, pair) in enumerate(predictions.items()):
        label = f"{width} Samples" if width != 1 else "1 Sample"
        if column_titles is not None:
            label = column_titles[width]
        axes[0, column].set_title(label)
        for row, (equalizer, values) in enumerate(zip(_WINDOW_EQUALIZER_COLORS, pair)):
            ax = axes[row, column]
            values = np.asarray(values).reshape(-1)
            for index, (level, mask) in enumerate(zip(levels, masks)):
                if mask.any():
                    ax.hist(values[mask], bins=bins, histtype="step", density=True,
                            linewidth=1.4, color=_HIDDEN_NEURON_COLORS[index], label=f"TX = {level}")
            for index, threshold in enumerate(thresholds):
                ax.axvline(threshold, color="0.25", linestyle="--", linewidth=1,
                           label="Fixed PAM4 thresholds" if index == 0 else None)
            if column == 0:
                ax.set_ylabel(f"{equalizer}\nProbability Density")
            if row == 1:
                ax.set_xlabel("Equalized Amplitude")
            ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    fig.suptitle(title)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=5)
    fig.savefig(output_dir / "equalized_output_distributions.png", dpi=300)


def _set_noise_ber_scale(axis, values, resolution):
    if min(values) > 0:
        axis.set_yscale("log")
    else:
        # Keep zero-error observations at zero and mark the one-error resolution.
        axis.set_yscale("symlog", linthresh=resolution)
        axis.yaxis.set_major_formatter(
            lambda value, _: "0 obs." if value == 0 else f"{value:.2g}" if value >= resolution else ""
        )
        axis.axhline(resolution, color="0.4", linestyle=":", linewidth=1,
                     label=f"One bit error ({resolution:.3g})")
        if max(values) == 0:
            axis.set_ylim(0, 2 * resolution)
        else:
            axis.set_ylim(bottom=0)


def plot_noise_power_comparison(results, fixed_results, output_dir, resolution, reference_db):
    """Save the noise-sweep comparisons with matching equalizer colours and fit styles."""
    noise_label = "Receiver Noise Power (dB)"
    powers = sorted({row["evaluation_noise_db"] for row in results})
    retrained = (results, "retrained", "-", "o")
    fixed = (fixed_results, f"fixed at {reference_db:g} dB", "--", "s")
    for metric, label, comparison, filename, groups in (
        ("validation_ber", "Observed Validation BER", "Retrained Equalizers",
         "retrained_ber_vs_noise_power.png", (retrained,)),
        ("validation_mse", "Validation MSE", "Retrained Equalizers",
         "retrained_mse_vs_noise_power.png", (retrained,)),
        ("validation_ser", "Validation SER", "Retrained Equalizers",
         "retrained_ser_vs_noise_power.png", (retrained,)),
        ("validation_ber", "Observed Validation BER", f"Equalizers Fixed at {reference_db:g} dB",
         "fixed_ber_vs_noise_power.png", (fixed,)),
        ("validation_ber", "Observed Validation BER", "Retrained and Fixed Equalizers",
         "ber_comparison_vs_noise_power.png", (retrained, fixed)),
    ):
        fig, ax = plt.subplots(figsize=(7.6, 4.6), layout="constrained")
        values = []
        for rows, fit, style, marker in groups:
            for equalizer, color in _WINDOW_EQUALIZER_COLORS.items():
                equalizer_rows = [row for row in rows if row["equalizer"] == equalizer]
                rates = [row[metric] for row in equalizer_rows]
                values.extend(rates)
                ax.plot([row["evaluation_noise_db"] for row in equalizer_rows], rates,
                        color=color, linestyle=style, marker=marker,
                        markerfacecolor="none" if style == "--" else color,
                        label=f"{equalizer} ({fit})", clip_on=False)
        if metric == "validation_ber":
            _set_noise_ber_scale(ax, values, resolution)
        ax.set_xticks(powers)
        ax.set_xlabel(noise_label)
        ax.set_ylabel(label)
        ax.set_title(f"{label} vs. Receiver Noise Power\n{comparison}")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend()
        fig.savefig(output_dir / filename, dpi=300)

    fig, ax = plt.subplots(figsize=(7.6, 4.6), layout="constrained")
    undefined = False
    for rows, fit, style, marker in (retrained, fixed):
        mlps = [row for row in rows if row["equalizer"] == "MLP"]
        reductions = [row["ber_reduction_percent"] for row in mlps]
        undefined |= any(reduction is None for reduction in reductions)
        ax.plot([row["evaluation_noise_db"] for row in mlps],
                [np.nan if value is None else value for value in reductions],
                color=_WINDOW_EQUALIZER_COLORS["MLP"], linestyle=style,
                marker=marker, markerfacecolor="none" if style == "--" else None,
                label=f"MLP ({fit})")
    ax.axhline(0, color="0.35", linewidth=0.8)
    ax.set_xticks(powers)
    ax.set_xlabel(noise_label + ("\nGaps: FFE had zero observed bit errors" if undefined else ""))
    ax.set_ylabel("BER Reduction (%)")
    ax.set_title("MLP Validation BER Reduction Relative to the Matched FFE")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.savefig(output_dir / "mlp_ber_reduction_vs_noise_power.png", dpi=300)


def plot_noise_power_histories(results, histories, output_dir, resolution):
    """Save the validation learning curves and identify selected MLP checkpoints."""
    mlps = [row for row in results if row["equalizer"] == "MLP"]
    for history_index, label, filename in (
        (1, "Validation MSE", "mlp_validation_mse_vs_epoch.png"),
        (2, "Observed Validation BER", "mlp_validation_ber_vs_epoch.png"),
    ):
        fig, ax = plt.subplots(figsize=(8.6, 4.8), layout="constrained")
        values = []
        for index, row in enumerate(mlps):
            power = row["training_noise_db"]
            history = histories[power][history_index]
            values.extend(history)
            best = row["selected_epoch"]
            color = _HIDDEN_NEURON_COLORS[index % len(_HIDDEN_NEURON_COLORS)]
            ax.plot(range(1, len(history) + 1), history, color=color, label=f"{power:g} dB")
            ax.scatter(best, history[best - 1], color=color, edgecolor="white",
                       marker="D", zorder=4, clip_on=False)
        if history_index == 2:
            _set_noise_ber_scale(ax, values, resolution)
        elif min(values) > 0:
            ax.set_yscale("log")
        ax.scatter([], [], color="0.35", marker="D", label="Selected checkpoint")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.set_title(f"MLP {label} During Training by Receiver Noise Power")
        ax.grid(True, linestyle=":", alpha=0.6)
        fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=3)
        fig.savefig(output_dir / filename, dpi=300)


_CHANNEL_STYLES = {"LCD": ("-", "o"), "SSMF": ("--", "s")}


def plot_channel_comparison(results, output_dir, resolution):
    """Compare channel performance at the selected equalizer checkpoints."""
    tap_counts = sorted({row["input_taps"] for row in results})
    for metric, label, x_key, filename in (
        ("validation_ber", "Observed Validation BER", "input_taps", "validation_ber.png"),
        ("validation_ser", "Validation SER", "input_taps", "validation_ser.png"),
        ("normalized_validation_mse", "Validation MSE / Alphabet Variance", "input_taps",
         "normalized_validation_mse.png"),
        ("validation_ber", "Observed Validation BER", "weight_multiplications",
         "validation_ber_vs_multiplications.png"),
    ):
        fig, ax = plt.subplots(figsize=(7.6, 4.6), layout="constrained")
        for channel, (style, marker) in _CHANNEL_STYLES.items():
            for equalizer, color in _WINDOW_EQUALIZER_COLORS.items():
                rows = [r for r in results if r["channel"] == channel and r["equalizer"] == equalizer]
                ax.plot([r[x_key] for r in rows], [r[metric] for r in rows], linestyle=style,
                        marker=marker, color=color, label=f"{channel} {equalizer}", clip_on=False)
        if x_key == "input_taps":
            ax.set_xticks(tap_counts)
            ax.set_xlabel("Input Taps")
        else:
            ax.set_xscale("log")
            ax.set_xlabel("Weight Multiplications per Prediction")
        if metric == "validation_ber":
            _set_noise_ber_scale(ax, [r[metric] for r in results], resolution)
        elif metric == "validation_ser":
            _set_window_rate_scale(ax, [r[metric] for r in results], 2 * resolution)
        ax.set_ylabel(label)
        title = f"LCD and SSMF {label}"
        if x_key == "weight_multiplications":
            title += " vs. Computational Cost"
        ax.set_title(title)
        ax.grid(True, linestyle=":", alpha=0.6)
        fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=3)
        fig.savefig(output_dir / filename, dpi=300)

    fig, ax = plt.subplots(figsize=(7.6, 4.6), layout="constrained")
    undefined = False
    for channel, (style, marker) in _CHANNEL_STYLES.items():
        mlps = [r for r in results if r["channel"] == channel and r["equalizer"] == "MLP"]
        reductions = [r["ber_reduction_percent"] for r in mlps]
        undefined |= any(value is None for value in reductions)
        ax.plot(tap_counts, [np.nan if value is None else value for value in reductions],
                linestyle=style, marker=marker, color=_WINDOW_EQUALIZER_COLORS["MLP"], label=channel)
    ax.axhline(0, color="0.35", linewidth=0.8)
    ax.set_xticks(tap_counts)
    ax.set_xlabel("Input Taps" + ("\nGaps: FFE had zero observed bit errors" if undefined else ""))
    ax.set_ylabel("Observed BER Reduction (%)")
    ax.set_title("MLP BER Reduction Relative to the Matched FFE")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.savefig(output_dir / "mlp_ber_reduction.png", dpi=300)


def plot_channel_histories(results, histories, output_dir, resolution):
    """Show native-scale MSE by channel and BER with the selected epochs."""
    mlps = [row for row in results if row["equalizer"] == "MLP"]
    tap_counts = sorted({row["input_taps"] for row in mlps})
    fig_mse, axes = plt.subplots(1, 2, figsize=(10.8, 4.6), layout="constrained")
    fig_ber, ber_ax = plt.subplots(figsize=(8.6, 4.8), layout="constrained")
    for mse_ax, (channel, (style, _)) in zip(axes, _CHANNEL_STYLES.items()):
        for row in (r for r in mlps if r["channel"] == channel):
            taps = row["input_taps"]
            color = _HIDDEN_NEURON_COLORS[tap_counts.index(taps) % len(_HIDDEN_NEURON_COLORS)]
            train_mse, val_mse, val_ber = histories[channel, taps]
            epochs = range(1, len(val_ber) + 1)
            best = row["selected_epoch"]
            mse_ax.semilogy(epochs, train_mse, "--", color=color, label=f"{taps} taps, training")
            mse_ax.semilogy(epochs, val_mse, color=color, label=f"{taps} taps, validation")
            ber_ax.plot(epochs, val_ber, style, color=color, label=f"{channel}, {taps} taps")
            ber_ax.scatter(best, val_ber[best - 1], color=color, edgecolor="white",
                           marker="D", zorder=4, clip_on=False)
        mse_ax.set_title(channel)
        mse_ax.set_xlabel("Epoch")
        mse_ax.set_ylabel("Raw MSE (Native Amplitude Scale)")
        mse_ax.grid(True, linestyle=":", alpha=0.6)
    fig_mse.suptitle("MLP Training and Validation MSE by Channel")
    fig_mse.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    fig_mse.savefig(output_dir / "mse_vs_epoch.png", dpi=300)

    _set_noise_ber_scale(ber_ax, [value for history in histories.values() for value in history[2]],
                         resolution)
    ber_ax.scatter([], [], color="0.35", marker="D", label="Selected checkpoint")
    ber_ax.set_xlabel("Epoch")
    ber_ax.set_ylabel("Observed Validation BER")
    ber_ax.set_title("MLP Validation BER During Training by Channel and Tap Count")
    ber_ax.grid(True, linestyle=":", alpha=0.6)
    fig_ber.legend(*ber_ax.get_legend_handles_labels(), loc="outside lower center", ncols=3)
    fig_ber.savefig(output_dir / "validation_ber_vs_epoch.png", dpi=300)


def _channel_density(ax, values, targets, levels, bins, *, by_index=False):
    values = np.asarray(values).reshape(-1)
    for index, level in enumerate(levels):
        mask = targets == level
        if mask.any():
            label = f"Symbol index {index}" if by_index else f"TX = {level:.4g}"
            ax.hist(values[mask], bins=bins, histtype="step", density=True,
                    linewidth=1.4, color=_HIDDEN_NEURON_COLORS[index], label=label)
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)


def plot_channel_distributions(received, predictions, output_dir):
    """Plot native-scale distributions before and after equalization."""
    fig, axes = plt.subplots(1, len(received), figsize=(10.8, 4.6), layout="constrained")
    for ax, (channel, (rx, targets, levels)) in zip(axes, received.items()):
        rx = np.asarray(rx)
        _channel_density(ax, rx, np.asarray(targets), np.asarray(levels),
                         np.linspace(rx.min(), rx.max(), 101))
        ax.set_title(channel)
        ax.set_xlabel("Received Centre-Sample Amplitude")
        ax.set_ylabel("Probability Density")
        ax.legend()
    fig.suptitle("Received Amplitude Before Equalization")
    fig.savefig(output_dir / "received_amplitude_distributions.png", dpi=300)

    fig, axes = plt.subplots(2, len(predictions), figsize=(12.4, 6), sharex="col",
                             squeeze=False, layout="constrained")
    for channel, (_, targets, levels) in received.items():
        series = [
            (column, taps, pair) for column, ((name, taps), pair) in enumerate(predictions.items())
            if name == channel
        ]
        outputs = [np.asarray(output) for _, _, pair in series for output in pair]
        bins = np.linspace(min(float(levels[0]), *(out.min() for out in outputs)),
                           max(float(levels[-1]), *(out.max() for out in outputs)), 101)
        thresholds = decision_thresholds(levels).tolist()
        first_column = series[0][0]
        for column, taps, pair in series:
            axes[0, column].set_title(f"{channel}, {taps} taps")
            for row, (equalizer, out) in enumerate(zip(_WINDOW_EQUALIZER_COLORS, pair)):
                ax = axes[row, column]
                if row != 0 or column != first_column:
                    ax.sharey(axes[0, first_column])
                _channel_density(ax, out, np.asarray(targets), np.asarray(levels), bins, by_index=True)
                for index, threshold in enumerate(thresholds):
                    ax.axvline(threshold, color="0.25", linestyle="--", linewidth=1,
                               label="Fixed PAM4 thresholds" if index == 0 else None)
                if column == first_column:
                    ax.set_ylabel(f"{equalizer}\nProbability Density")
                if row == 1:
                    ax.set_xlabel("Equalized Amplitude")
    fig.suptitle("Equalized Output Distributions on the Native Channel Scales")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=5)
    fig.savefig(output_dir / "equalized_amplitude_distributions.png", dpi=300)
