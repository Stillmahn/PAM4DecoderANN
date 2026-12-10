# Optical link parameters

N_TAPS = 9
NOISE_POWER_DB = -20

# Dataset parameters

N_TRAIN = 50000
N_VALIDATION = 100000
N_TEST = 100000

TRAIN_SEED = 42
VALIDATION_SEED = 43
TEST_SEED = 44

# Neural network parameters

N_INPUT = N_TAPS
N_HIDDEN = 16
N_OUTPUT = 1

ACTIVATION = "tanh"

# Training parameters

LEARNING_RATE = 0.001
BATCH_SIZE = 256
MAX_EPOCHS = 500