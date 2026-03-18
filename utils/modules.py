from turtle import forward
import torch
import torch.nn as nn


class FiLM(nn.Module):

    """
    Feature-wise Linear Modulation
    """

    def __init__(self, in_features, out_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features=in_features, out_features=out_features),
            nn.ReLU(),
            nn.Linear(in_features=out_features, out_features=out_features * 2)
        )

    def forward(self, x, cond):
        gamma_beta = self.net(cond)
        gamma, beta = gamma_beta.chunk(2, dim=1)
        return gamma * x + beta
    

class WeightedMSELoss(nn.Module):

    def __init__(self, n_cont: int):
        super().__init__()
        self.n_cont = n_cont

    #TODO: Review that this works
    def forward(
        self, 
        inputs, 
        targets, 
        weights = None, 
        cat_weight_lambda: float = None):
        mse = nn.MSELoss(reduction='none' if weights is not None else 'mean')
        if weights is not None:
            if cat_weight_lambda is not None:
                losses = (
                    cat_weight_lambda * mse(inputs[:, :-self.n_cont], targets[:, :-self.n_cont]).mean(dim=1)
                ) + mse(inputs[:, -self.n_cont:], targets[:, -self.n_cont:]).mean(dim=1)
            else:
                losses = mse(inputs, targets).mean(dim=1)

            return (losses * weights).mean()
        else:
            if cat_weight_lambda is not None:
                losses = cat_weight_lambda * mse(
                    inputs[:, :-self.n_cont], 
                    targets[:, :-self.n_cont]
                ) + mse(inputs[:, -self.n_cont:], targets[:, -self.n_cont:])
            else:
                losses = mse(inputs, targets)

            return losses


class CustomMSE(nn.Module):
    def __init__(self, n_cont: int):
        super().__init__()
        self.n_cont = n_cont

    def forward(self, inputs, targets, cat_weight: float = None):
        if cat_weight is not None and self.n_cont > 0:
            cat_loss = (inputs[:, :-self.n_cont] - targets[:, :-self.n_cont]) ** 2
            cont_loss = (inputs[:, -self.n_cont:] - targets[:, -self.n_cont:]) ** 2

            loss = torch.cat(
                [cat_loss * cat_weight, cont_loss],
                dim=1
            )
        else:
            loss = (inputs - targets) ** 2

        return loss.mean()