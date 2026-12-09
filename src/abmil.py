"""ABMIL model definition (verbatim Sel 9 architecture + optional P11 mask)."""
from __future__ import annotations

try:
    import torch
    import torch.nn as nn

    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


def expected_abmil_param_count(in_dim: int = 1920, hidden: int = 256, attn: int = 128) -> int:
    """Analytical parameter count for MILNet:
    Linear(in_dim, hidden) + Linear(hidden, attn) + Linear(attn, 1) + Linear(hidden, 1).
    For (1920, 256, 128) this equals 525,058."""
    return (in_dim * hidden + hidden) + (hidden * attn + attn) + (attn * 1 + 1) + (hidden * 1 + 1)


if HAVE_TORCH:

    class MILNet(nn.Module):
        def __init__(self, in_dim: int = 1920, hidden: int = 256, attn: int = 128,
                     dropout: float = 0.25, pooling: str = "attention"):
            super().__init__()
            self.pooling = pooling
            self.proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout))
            self.V = nn.Linear(hidden, attn)
            self.w = nn.Linear(attn, 1)
            self.cls = nn.Linear(hidden, 1)

        def forward(self, h: torch.Tensor, mask: torch.Tensor | None = None):
            """h: (K, in_dim). If mask (bool tensor of length K) is given, keep only
            mask==True patches BEFORE projection and attention softmax (P11)."""
            if mask is not None:
                m = torch.as_tensor(mask, dtype=torch.bool, device=h.device)
                h = h[m]
            h = self.proj(h.float())
            a = None
            if self.pooling == "attention":
                a = torch.softmax(self.w(torch.tanh(self.V(h))).squeeze(-1), dim=0)
                z = (a.unsqueeze(-1) * h).sum(0)
            elif self.pooling == "mean":
                z = h.mean(0)
            elif self.pooling == "max":
                z = h.max(0).values
            else:
                raise ValueError(self.pooling)
            return self.cls(z).squeeze(-1), a


def count_parameters(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))
