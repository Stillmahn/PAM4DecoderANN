import matplotlib.pyplot as plt


def plot_signals(X, y, start=100, n_symbols=50):

    rx = X[:, X.shape[1] // 2]
    tx = y

    end = start + n_symbols
    n = range(start, end)

    fig, ax = plt.subplots(2, 1, figsize=(12, 6),
                           sharex=True)

    ax[0].step(n, tx[start:end], where="mid")
    ax[0].set_title("Transmitted PAM4 Symbols")
    ax[0].set_ylabel("Amplitude")
    ax[0].set_yticks([-3, -1, 1, 3])
    ax[0].grid()

    ax[1].plot(n, rx[start:end], ".-")
    ax[1].set_title("Received PAM4 Signal")
    ax[1].set_ylabel("Amplitude")
    ax[1].set_xlabel("Symbol Index")
    ax[1].grid()

    plt.tight_layout()
    plt.show()

def plot_distribution(X, y):

    rx = X[:, X.shape[1] // 2]
    tx = y

    plt.figure(figsize=(10, 5))

    for level in [-3, -1, 1, 3]:

        samples = rx[tx == level]

        plt.hist(samples, bins=60, alpha=0.5,
                 density=True, label=f"TX = {level}")

    plt.xlabel("Received Amplitude")
    plt.ylabel("Probability Density")
    plt.title("Received PAM4 Amplitude Distributions")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()