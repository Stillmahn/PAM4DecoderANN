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

from src.metrics import calculate_mse, calculate_ser, calculate_ber

print("9-tap FFE Validation Results")

print("MSE:", calculate_mse(y_val, y_pred))
print("SER:", calculate_ser(y_val, y_pred))
print("BER:", calculate_ber(y_val, y_pred))

#NEURAL NETWORK TIME
from src.mlp import MLP
import torch

#seed allows for reproduceable training every time i play it
torch.manual_seed(42)

model = MLP()

print(model)
print(model.hidden.weight)
print(model.hidden.bias)
print(model.output.weight)
print(model.output.bias)
n_parameters = sum(
    p.numel() for p in model.parameters()
)

print("Trainable parameters:", n_parameters)
x = X_train[100].float()
prediction = model(x)
print("ANN input:", x)
print("ANN output:", prediction)
print("Desired output:", y_train[100])

#normalize the data for efficiency snd avoiding vanishing gradient

mean = X_train.mean(dim=0)
std = X_train.std(dim=0)

X_train_norm = ((X_train - mean) / std).float()
X_val_norm = ((X_val - mean) / std).float()
X_test_norm = ((X_test - mean) / std).float()

print("Original mean:", X_train.mean(dim=0))
print("Original std:", X_train.std(dim=0))
print("Normalized mean:", X_train_norm.mean(dim=0))
print("Normalized std:", X_train_norm.std(dim=0))


#comparing between normalized and original

torch.manual_seed(42)
model_raw = MLP()
torch.manual_seed(42)
model_norm = MLP()
#TRAIN BOTH
from src.train import train_mlp
torch.manual_seed(42)
train_raw, val_raw = train_mlp(
    model_raw,
    X_train.float(),
    y_train,
    X_val.float(),
    y_val
)

torch.manual_seed(42)
train_norm, val_norm = train_mlp(
    model_norm,
    X_train_norm,
    y_train,
    X_val_norm,
    y_val
)
from src.plotting import plot_normalization_comparison

plot_normalization_comparison(
    train_raw, val_raw,
    train_norm, val_norm,
    ffe_mse=0.16111022233963013
)