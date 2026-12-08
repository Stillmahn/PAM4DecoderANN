import config
from src.dataset import generate_dataset
from src.plotting import plot_signals, plot_distribution

X_train, y_train = generate_dataset(
    config.N_TRAIN,
    config.TRAIN_SEED,
    config.NOISE_POWER_DB,
    channel="LCD"
)

X_ssmf, y_ssmf = generate_dataset(
    config.N_TRAIN,
    config.TRAIN_SEED,
    config.NOISE_POWER_DB,
    channel="SSMF"
)

X_val, y_val = generate_dataset(
    config.N_VALIDATION,
    config.VALIDATION_SEED
)

X_test, y_test = generate_dataset(
    config.N_TEST,
    config.TEST_SEED
)

ssmf = ("SSMF", X_ssmf, y_ssmf)
plot_signals(X_train, y_train, comparison=ssmf)
plot_distribution(X_train, y_train, comparison=ssmf)

print("LCD training:", X_train.shape, y_train.shape)
print("SSMF comparison:", X_ssmf.shape, y_ssmf.shape)
print("LCD validation:", X_val.shape, y_val.shape)
print("LCD test:", X_test.shape, y_test.shape)

#ffe training

from src.ffe import train_ffe, apply_ffe

weights, bias = train_ffe(X_train, y_train)

print("FFE weights:", weights)
print("FFE bias:", bias)

y_pred = apply_ffe(X_val, weights, bias)

from src.plotting import plot_ffe_weights, plot_equalized
plot_ffe_weights(weights)
plot_equalized(X_val, y_val, y_pred)


# Extract only the centre tap
X_train_single = X_train[:, 4:5]
X_val_single = X_val[:, 4:5]

# Train single-tap FFE
w_single, b_single = train_ffe(
    X_train_single, y_train
)

# Apply single-tap FFE
y_pred_single = apply_ffe(
    X_val_single, w_single, b_single
)

mse_single = ((y_pred_single - y_val)**2).mean()
mse_ffe = ((y_pred - y_val)**2).mean()

print("1-tap FFE MSE:", mse_single.item())
print("9-tap FFE MSE:", mse_ffe.item())