import unittest
from pathlib import Path

import sglang


kernel_path = (
    Path(sglang.__file__).parent
    / "jit_kernel"
    / "csrc"
    / "moe"
    / "moe_align_kernel.cu"
)
kernel_source = kernel_path.read_text()


class TestRocmMoeAlignWaveMask(unittest.TestCase):
    def test_hip_shuffle_uses_required_64_bit_mask(self):
        self.assertIn(
            "decltype(device::kFullMask) mask = device::kFullMask", kernel_source
        )
        self.assertNotIn(
            "warp_exclusive_scan(int v, unsigned mask = 0xffffffffu)", kernel_source
        )


if __name__ == "__main__":
    unittest.main()
