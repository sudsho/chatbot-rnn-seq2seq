"""
masked NLL loss for variable-length targets.
"""
import torch
import torch.nn.functional as F


def masked_nll(logits, target, mask):
    """
    logits: (B, T, V)   raw logits
    target: (B, T)      gold ids
    mask:   (B, T)      bool, True for non-pad positions
    """
    log_probs = F.log_softmax(logits, dim=-1)
    gathered = log_probs.gather(2, target.unsqueeze(-1)).squeeze(-1)
    losses = -gathered * mask.float()
    n = mask.float().sum().clamp(min=1.0)
    return losses.sum() / n
