import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F


class SoftCrossEntropyLoss(nn.Module):
    """
    Cross Entropy Loss for soft targets (probability distributions).
    """
    def __init__(self, reduction='mean'):
        """
        Args:
            reduction (str): Specifies the reduction to apply to the output:
                             'none' | 'mean' | 'sum'.
        """
        super(SoftCrossEntropyLoss, self).__init__()
        self.reduction = reduction

    def forward(self, logits, target_probs):
        """
        Args:
            logits (Tensor): Raw model outputs (before softmax), shape [batch_size, num_classes].
            target_probs (Tensor): Soft labels, shape [batch_size, num_classes].
                                    Should be valid probabilities (rows sum to 1).
        Returns:
            Loss value (scalar if reduction is 'mean' or 'sum', else tensor of shape [batch_size]).
        """
        log_probs = F.log_softmax(logits, dim=1)
        loss = -torch.sum(target_probs * log_probs, dim=1)  # cross-entropy for each sample

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:  # 'none'
            return loss
