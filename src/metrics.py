import torch


def detect_symbols(y_pred, levels=(-3, -1, 1, 3)):

    levels = y_pred.new_tensor(levels)

    distances = torch.abs(
        y_pred.reshape(-1, 1) - levels
    )

    return torch.argmin(distances, dim=1)

def calculate_ser(y_true, y_pred, levels=(-3, -1, 1, 3)):

    true_indices = detect_symbols(y_true, levels)
    pred_indices = detect_symbols(y_pred, levels)

    errors = true_indices != pred_indices

    return errors.float().mean().item()

def calculate_ber(y_true, y_pred, levels=(-3, -1, 1, 3)):

    true_indices = detect_symbols(y_true, levels)
    pred_indices = detect_symbols(y_pred, levels)

    gray_map = torch.tensor([
        [0, 0],
        [0, 1],
        [1, 1],
        [1, 0]
    ], device=y_true.device)

    true_bits = gray_map[true_indices]
    pred_bits = gray_map[pred_indices]

    errors = true_bits != pred_bits

    return errors.float().mean().item()

def calculate_mse(y_true, y_pred):

    return ((y_true.flatten() - y_pred.flatten())**2).mean().item()