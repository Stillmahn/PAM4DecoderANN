import torch
import torch.nn as nn
import config

#class that the NN will init as
class MLP(nn.Module):

    def __init__(self, n_hidden=None, activation=None, n_input=None):
        super().__init__()
        if n_hidden is None:
            n_hidden = config.N_HIDDEN
        if activation is None:
            activation = config.ACTIVATION
        if n_input is None:
            n_input = config.N_INPUT
        #hidden layer N inputs and N hidden neurons
        self.hidden = nn.Linear(
            n_input,
            n_hidden
        )
        #tanh activations
        activation_class = {
            "tanh": nn.Tanh,
            "sigmoid": nn.Sigmoid,
            "relu": nn.ReLU
        }.get(activation.lower())
        if activation_class is None:
            raise ValueError(f"Unknown activation {activation!r}. Use Tanh, Sigmoid, or ReLU.")
        self.activation = activation_class()
        #N hiddens connected to 1 output
        self.output = nn.Linear(
            n_hidden,
            config.N_OUTPUT
        )
    #feedforward
    def forward(self, x):
        #inputs are transfered to hidden
        gamma = self.hidden(x)
        #gamma passed through tanh
        z = self.activation(gamma)
        #tanh passed through output
        y = self.output(z)

        return y
