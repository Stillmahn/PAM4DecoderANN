import torch
import torch.nn as nn
import config

#class that the NN will init as
class MLP(nn.Module):

    def __init__(self):
        super().__init__()
        #hidden layer N inputs and N hidden neurons
        self.hidden = nn.Linear(
            config.N_INPUT,
            config.N_HIDDEN
        )
        #tanh activations
        self.activation = nn.Tanh()
        #N hiddens connected to 1 output
        self.output = nn.Linear(
            config.N_HIDDEN,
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