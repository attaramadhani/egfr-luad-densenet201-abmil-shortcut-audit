"""Unit tests verifying src/abmil.MILNet matches legacy Sel 9 MILNet (P1, P2, P11)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.abmil import HAVE_TORCH, count_parameters, expected_abmil_param_count

if HAVE_TORCH:
    import torch
    import torch.nn as nn

    class LegacyMILNet(nn.Module):
        """Verbatim copy of Sel 9 MILNet from EGFR_DenseNet201_ABMIL.ipynb."""

        def __init__(self, in_dim=1920, hidden=256, attn=128, dropout=0.25, pooling="attention"):
            super().__init__()
            self.pooling = pooling
            self.proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout))
            self.V, self.w = nn.Linear(hidden, attn), nn.Linear(attn, 1)
            self.cls = nn.Linear(hidden, 1)

        def forward(self, h):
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


class TestABMILIdentik(unittest.TestCase):
    def test_expected_param_count_arithmetic(self):
        expected = 1920 * 256 + 256 + 256 * 128 + 128 + 128 + 1 + 256 + 1
        self.assertEqual(expected, 525058)
        self.assertEqual(expected_abmil_param_count(1920, 256, 128), 525058)

    @unittest.skipUnless(HAVE_TORCH, "PyTorch not installed in local environment")
    def test_milnet_matches_legacy_and_mask(self):
        from src.abmil import MILNet

        torch.manual_seed(42)
        x = torch.randn(100, 1920, dtype=torch.float16)

        for pool in ("attention", "mean", "max"):
            m_new = MILNet(1920, 256, 128, 0.25, pooling=pool).eval()
            m_old = LegacyMILNet(1920, 256, 128, 0.25, pooling=pool).eval()
            m_old.load_state_dict(m_new.state_dict())

            self.assertEqual(count_parameters(m_new), 525058)
            with torch.no_grad():
                lg_new, a_new = m_new(x)
                lg_old, a_old = m_old(x)
                self.assertLess(float((lg_new - lg_old).abs().max()), 1e-6)
                if pool == "attention":
                    self.assertLess(float((a_new - a_old).abs().max()), 1e-6)

                all_true = torch.ones(100, dtype=torch.bool)
                lg_all, _ = m_new(x, mask=all_true)
                self.assertLess(float((lg_all - lg_new).abs().max()), 1e-6)

                mask = torch.ones(100, dtype=torch.bool)
                mask[:10] = False
                lg_masked, _ = m_new(x, mask=mask)
                lg_sliced, _ = m_new(x[mask])
                self.assertLess(float((lg_masked - lg_sliced).abs().max()), 1e-6)


if __name__ == "__main__":
    unittest.main()
