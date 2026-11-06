import unittest
from unittest import mock

import torch

from sglang.srt.layers import mhc


class TestMhcTorchFallback(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20260731)
        self.hc_mult = 4
        self.eps = 1e-6
        self.mixes = torch.randn(2, 3, self.hc_mult * (2 + self.hc_mult))
        self.hc_scale = torch.tensor([0.8, 1.1, 0.7])
        self.hc_base = torch.randn(self.hc_mult * (2 + self.hc_mult)) * 0.1

    def reference(self, sinkhorn_iters):
        hc = self.hc_mult
        pre = (
            torch.sigmoid(
                self.mixes[..., :hc] * self.hc_scale[0] + self.hc_base[:hc]
            )
            + self.eps
        )
        post = 2 * torch.sigmoid(
            self.mixes[..., hc : 2 * hc] * self.hc_scale[1]
            + self.hc_base[hc : 2 * hc]
        )
        comb = (
            self.mixes[..., 2 * hc :] * self.hc_scale[2]
            + self.hc_base[2 * hc :]
        ).view(2, 3, hc, hc)
        comb = torch.exp(comb - comb.amax(dim=-1, keepdim=True))
        comb = comb / comb.sum(dim=-1, keepdim=True) + self.eps
        comb = comb / (comb.sum(dim=-2, keepdim=True) + self.eps)
        for _ in range(sinkhorn_iters - 1):
            comb = comb / (comb.sum(dim=-1, keepdim=True) + self.eps)
            comb = comb / (comb.sum(dim=-2, keepdim=True) + self.eps)
        return pre, post, comb

    def test_matches_tilelang_operation_order(self):
        for sinkhorn_iters in (1, 20):
            with self.subTest(sinkhorn_iters=sinkhorn_iters):
                actual = mhc._hc_split_sinkhorn_torch(
                    self.mixes,
                    self.hc_scale,
                    self.hc_base,
                    self.hc_mult,
                    sinkhorn_iters,
                    self.eps,
                )
                expected = self.reference(sinkhorn_iters)
                for actual_tensor, expected_tensor in zip(actual, expected):
                    torch.testing.assert_close(
                        actual_tensor, expected_tensor, rtol=0, atol=0
                    )

    def test_public_entrypoint_avoids_tilelang_when_unavailable(self):
        with (
            mock.patch.object(mhc, "_tilelang_available", False),
            mock.patch.object(
                mhc,
                "hc_split_sinkhorn_kernel",
                side_effect=AssertionError("TileLang kernel must not be called"),
            ),
        ):
            actual = mhc.hc_split_sinkhorn(
                self.mixes,
                self.hc_scale,
                self.hc_base,
                self.hc_mult,
                20,
                self.eps,
            )
        expected = self.reference(20)
        for actual_tensor, expected_tensor in zip(actual, expected):
            torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
