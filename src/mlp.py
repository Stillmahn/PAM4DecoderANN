import torch
import torch.nn as nn
import config

#class that the NN will init as
class MLP(nn.Module):

    def __init__(self, n_hidden=None):
        super().__init__()
        if n_hidden is None:
            n_hidden = config.N_HIDDEN
        #hidden layer N inputs and N hidden neurons
        self.hidden = nn.Linear(
            config.N_INPUT,
            n_hidden
        )
        #tanh activations
        self.activation = nn.Tanh()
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
