import torch


LCD_LEVELS = (-3, -1, 1, 3)


def decision_thresholds(levels=LCD_LEVELS):
    """Fixed nearest-symbol boundaries for a PAM4 alphabet in index order."""
    levels = torch.as_tensor(levels, dtype=torch.float64)
    return (levels[:-1] + levels[1:]) / 2


def detect_symbols(y_pred, levels=LCD_LEVELS):

    dtype = y_pred.dtype if y_pred.is_floating_point() else torch.get_default_dtype()
    levels = torch.as_tensor(levels, dtype=dtype, device=y_pred.device)

    # Nearest-symbol detection uses the midpoints between adjacent levels.
    distances = torch.abs(
        y_pred.reshape(-1, 1) - levels
    )

    return torch.argmin(distances, dim=1)

def calculate_ser(y_true, y_pred, levels=LCD_LEVELS):

    true_indices = detect_symbols(y_true, levels)
    pred_indices = detect_symbols(y_pred, levels)

    errors = true_indices != pred_indices

    return errors.float().mean().item()

def calculate_ber(y_true, y_pred, levels=LCD_LEVELS):
    return _bit_error_mask(y_true, y_pred, levels).float().mean().item()


def count_bit_errors(y_true, y_pred, levels=LCD_LEVELS):
    errors = _bit_error_mask(y_true, y_pred, levels)
    return errors.count_nonzero().item(), errors.numel()


def _bit_error_mask(y_true, y_pred, levels):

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

    return errors

def calculate_mse(y_true, y_pred):

    return ((y_true.flatten() - y_pred.flatten())**2).mean().item()
