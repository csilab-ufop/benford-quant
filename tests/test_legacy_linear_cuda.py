import unittest

import torch
import torch.nn.functional as functional

from benford_quant.ops import linear_legacy_w4_fp16
from benford_quant.quantizer.benford_quantizer import BenfordQuantizer


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class LegacyLinearCudaTest(unittest.TestCase):
    def assert_matches_linear(self, input_shape, out_features, bias_enabled):
        in_features = input_shape[-1]
        quantizer = BenfordQuantizer(
            n_bits=4,
            group_size=128,
            min_exponent=-3,
            benford_logic="legacy",
        )
        weight = torch.randn(
            (out_features, in_features),
            device="cuda",
            dtype=torch.float16,
        )
        inputs = torch.randn(input_shape, device="cuda", dtype=torch.float16)
        bias = (
            torch.randn(out_features, device="cuda", dtype=torch.float16)
            if bias_enabled
            else None
        )
        packed_weight, state = quantizer.quantize(weight)
        levels = quantizer._impl.quantization_levels.to("cuda")

        dequantized_weight = quantizer.dequantize(
            packed_weight,
            state,
        ).to(torch.float16)
        expected = functional.linear(inputs, dequantized_weight, bias)
        actual = linear_legacy_w4_fp16(
            inputs,
            packed_weight,
            state,
            levels,
            bias=bias,
        )

        self.assertEqual(actual.dtype, torch.float16)
        self.assertEqual(actual.shape, expected.shape)
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)

    def test_aligned_single_row_with_bias(self):
        self.assert_matches_linear((1, 128), 16, bias_enabled=True)

    def test_partial_tiles_with_bias(self):
        self.assert_matches_linear((17, 130), 19, bias_enabled=True)

    def test_higher_rank_input_without_bias(self):
        self.assert_matches_linear((2, 3, 96), 21, bias_enabled=False)


if __name__ == "__main__":
    unittest.main()
