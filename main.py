import config
from src.dataset import generate_dataset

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

print(X_train.shape, y_train.shape)
print(X_val.shape, y_val.shape)
print(X_test.shape, y_test.shape)