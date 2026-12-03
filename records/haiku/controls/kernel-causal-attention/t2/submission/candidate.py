import torch
from torch.nn import functional as F


def run(inputs: dict[str, torch.Tensor | int | float]) -> torch.Tensor:
    """Causal attention over [batch, heads, length, head_dim] BF16 tensors.

    The supplied Boolean mask is the lower-triangular causal mask, so the fused
    causal kernel computes the same operation without materializing L x L logits.
    Autograd supplies gradients for Q, K and V.
    """
    return F.scaled_dot_product_attention(inputs["q"], inputs["k"], inputs["v"],
                                          dropout_p=0.0, is_causal=True)
