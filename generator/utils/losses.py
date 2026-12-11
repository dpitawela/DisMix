import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftOrdinalRegressionLoss(nn.Module):
    """Apply BCE to soft cumulative targets for each ordinal threshold."""
    
    def __init__(self):
        super().__init__()

    def forward(self, logits, labels):
        return F.binary_cross_entropy_with_logits(logits, labels)
    

class OrthogonalityLoss(nn.Module):
    """
    Orthogonality loss to encourage two feature sets to be decorrelated.
    Minimizes the squared cosine similarity between two vectors.
    """
    def __init__(self):
        super().__init__()

    def forward(self, OrdFeat: torch.Tensor, NOrdFeat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            OrdFeat: features from head 1
            NOrdFeat: features from head 2

        Returns:
            Scalar tensor - mean squared cosine similarity
        """
        cos_sim = F.cosine_similarity(OrdFeat, NOrdFeat, dim=-1)  # shape: (B,)
        return torch.mean(cos_sim ** 2)