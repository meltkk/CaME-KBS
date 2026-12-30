"""Label-free V5.1 inference from the frozen V4 and PathChoice log probabilities.

This is the compact NYC readout. The validation-selected mixing weight for
the additional discovery expert is zero. No discovery checkpoint is needed
by this readout. Use v51.py for the exact locked experimental pipeline.
"""
import torch


def balanced_scores(base, choice, group, policy):
    """Inputs are [batch, catalog], group=0 recent, 1 prior only, 2 never seen.

    base and choice must be log probabilities normalized over the same
    catalog. Returns ranking utilities, not normalized probabilities.
    """
    if base.shape != choice.shape or base.shape != group.shape or base.ndim != 2:
        raise ValueError("Inconsistent catalog shapes")
    u, v, w = policy
    if w != 0:
        raise ValueError("A nonzero discovery expert requires v51.pools")
    earlier, new = group == 1, group == 2
    correction = 1 + (choice - base).clamp(-.7, .7)
    mass = base.masked_fill(~new, -torch.inf).logsumexp(1, keepdim=True).exp()
    confidence = .65 + .35*(mass/.35).clamp_max(1.)
    return torch.where(earlier, base + u*correction,
                       torch.where(new, base + v*confidence, base))


@torch.no_grad()
def recommend(base, choice, group, policy, k=10):
    if k < 1 or k > base.size(1):
        raise ValueError("Invalid list size")
    return balanced_scores(base, choice, group, policy).topk(k, dim=1).indices
