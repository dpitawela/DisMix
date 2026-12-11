import torch
import torch.nn as nn   


class AlphaModel(nn.Module):
    """Store learnable weights of the training objectives."""
    
    def __init__(self):
        super().__init__()

        init_vals = torch.full((13,), 0.5, requires_grad=True)
        self._alphas_param = nn.Parameter(init_vals)

    @property
    def alphas(self):
        return self._alphas_param
