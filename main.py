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
