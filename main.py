import config
from src.dataset import generate_dataset
from src.plotting import plot_signals, plot_distribution

X_train, y_train = generate_dataset(
    config.N_TRAIN,
    config.TRAIN_SEED
)

X_val, y_val = generate_dataset(
    config.N_VALIDATION,
    config.VALIDATION_SEED
)

X_test, y_test = generate_dataset(
    config.N_TEST,
    config.TEST_SEED
)

plot_signals(X_train, y_train)
X_train, y_train = generate_dataset(
    config.N_TRAIN,
    config.TRAIN_SEED
)
plot_distribution(X_train, y_train)
print(X_train.shape, y_train.shape)
print(X_val.shape, y_val.shape)
print(X_test.shape, y_test.shape)