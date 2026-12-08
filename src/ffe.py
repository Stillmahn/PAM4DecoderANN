import torch

def train_ffe(X, y):

    # Add a column of ones for the bias vals
    ones = X.new_ones((X.shape[0], 1))

    A = torch.cat((X, ones), dim=1)

    # Solve the least-squares problem with torch
    theta = torch.linalg.lstsq(A, y).solution

    weights = theta[:-1]
    bias = theta[-1]

    return weights, bias


def apply_ffe(X, weights, bias):

    return X @ weights + bias