import torch
import torch.nn as nn   

class AlphaModel(nn.Module):
    def __init__(self):
        super().__init__()

        init_vals = torch.tensor(
            [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
            requires_grad=True
            )
        self._alphas_param = nn.Parameter(init_vals)

    @property
    def alphas(self):
        return self._alphas_param