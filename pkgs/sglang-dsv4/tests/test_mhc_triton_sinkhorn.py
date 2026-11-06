import inspect
import unittest
from unittest import mock

import torch

from sglang.srt.layers import mhc


class TestMhcTritonSinkhorn(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20260731)
        self.hc_mult = 4
        self.eps = 1e-6
        self.mixes = torch.randn(2, 3, self.hc_mult * (2 + self.hc_mult))
        self.hc_scale = torch.tensor([0.8, 1.1, 0.7])
        self.hc_base = torch.randn(self.hc_mult * (2 + self.hc_mult)) * 0.1

    def test_cpu_keeps_the_torch_reference_path(self):
        self.assertFalse(
            mhc._can_use_hc_split_sinkhorn_triton(self.mixes, self.hc_mult, 20)
        )

    def test_no_tilelang_dispatch_prefers_triton_when_supported(self):
        sentinel = tuple(torch.tensor(i) for i in range(3))
        with (
            mock.patch.object(mhc, "_tilelang_available", False),
            mock.patch.object(
                mhc, "_can_use_hc_split_sinkhorn_triton", return_value=True
            ),
            mock.patch.object(
                mhc, "_hc_split_sinkhorn_triton", return_value=sentinel
            ) as triton_fallback,
            mock.patch.object(
                mhc,
                "_hc_split_sinkhorn_torch",
                side_effect=AssertionError("eager torch fallback must not run"),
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
        self.assertIs(actual, sentinel)
        triton_fallback.assert_called_once()

    def test_kernel_source_keeps_asymmetric_sinkhorn_order(self):
        if not mhc._triton_available:
            self.skipTest("Triton is not installed")
        source = inspect.getsource(mhc._hc_split_sinkhorn_triton_kernel.fn)
        operations = (
            "row_max = tl.max",
            "matrix = tl.exp",
            "matrix = matrix / row_sum[:, None] + EPS",
            "matrix = matrix / (col_sum[None, :] + EPS)",
            "for _ in range(SINKHORN_ITERS - 1)",
        )
        positions = [source.index(operation) for operation in operations]
        self.assertEqual(positions, sorted(positions))

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.version.hip is not None,
        "requires a ROCm GPU",
    )
    def test_gfx_triton_matches_torch_reference(self):
        device = torch.device("cuda")
        mixes = self.mixes.to(device)
        hc_scale = self.hc_scale.to(device)
        hc_base = self.hc_base.to(device)
        expected = mhc._hc_split_sinkhorn_torch(
            mixes, hc_scale, hc_base, self.hc_mult, 20, self.eps
        )
        actual = mhc._hc_split_sinkhorn_triton(
            mixes, hc_scale, hc_base, self.hc_mult, 20, self.eps
        )
        for actual_tensor, expected_tensor in zip(actual, expected):
            torch.testing.assert_close(
                actual_tensor, expected_tensor, rtol=2e-4, atol=2e-5
            )


if __name__ == "__main__":
    unittest.main()
