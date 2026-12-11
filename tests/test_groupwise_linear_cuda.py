import unittest

import torch
import torch.nn.functional as functional

from benford_quant.ops import linear_groupwise_w4_fp16
from benford_quant.quantizer.benford_quantizer import BenfordQuantizer


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class GroupwiseLinearCudaTest(unittest.TestCase):
    def assert_matches_linear(
        self,
        input_shape,
        out_features,
        bias_enabled,
        weight_dtype=torch.float16,
    ):
        in_features = input_shape[-1]
        quantizer = BenfordQuantizer(
            n_bits=4,
            group_size=128,
            min_exponent=-3,
            benford_logic="groupwise",
        )
        weight = torch.randn(
            (out_features, in_features),
            device="cuda",
            dtype=weight_dtype,
        )
        inputs = torch.randn(input_shape, device="cuda", dtype=torch.float16)
        bias = (
            torch.randn(out_features, device="cuda", dtype=torch.float16)
            if bias_enabled
            else None
        )
        packed_weight, state = quantizer.quantize(weight)

        dequantized_weight = quantizer.dequantize(
            packed_weight,
            state,
        ).to(torch.float16)
        expected = functional.linear(inputs, dequantized_weight, bias)
        actual = linear_groupwise_w4_fp16(
            inputs,
            packed_weight,
            state,
            group_size=128,
            min_level=quantizer._impl.min_level,
            bias=bias,
        )

        self.assertEqual(actual.dtype, torch.float16)
        self.assertEqual(actual.shape, expected.shape)
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)

    def test_aligned_weight_with_bias_and_fp16_metadata(self):
        self.assert_matches_linear(
            (1, 128),
            32,
            bias_enabled=True,
            weight_dtype=torch.float16,
        )

    def test_groups_cross_weight_rows_with_fp32_metadata(self):
        self.assert_matches_linear(
            (1, 130),
            19,
            bias_enabled=False,
            weight_dtype=torch.float32,
        )

    def test_higher_rank_single_row(self):
        self.assert_matches_linear(
            (1, 1, 256),
            17,
            bias_enabled=True,
        )

    def test_preserves_zero_positive_group_behavior(self):
        quantizer = BenfordQuantizer(
            n_bits=4,
            group_size=128,
            min_exponent=-3,
            benford_logic="groupwise",
        )
        weight = torch.linspace(
            0.0,
            1.0,
            128,
            device="cuda",
            dtype=torch.float16,
        ).reshape(1, 128)
        inputs = torch.randn((1, 128), device="cuda", dtype=torch.float16)
        packed_weight, state = quantizer.quantize(weight)
        actual = linear_groupwise_w4_fp16(
            inputs,
            packed_weight,
            state,
            group_size=128,
            min_level=quantizer._impl.min_level,
        )
        self.assertTrue(torch.equal(actual, torch.zeros_like(actual)))

    def test_non_default_stream(self):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            quantizer = BenfordQuantizer(
                n_bits=4,
                group_size=128,
                min_exponent=-3,
                benford_logic="groupwise",
            )
            weight = torch.randn(
                (23, 256),
                device="cuda",
                dtype=torch.float16,
            )
            inputs = torch.randn((1, 256), device="cuda", dtype=torch.float16)
            packed_weight, state = quantizer.quantize(weight)
            expected = functional.linear(
                inputs,
                quantizer.dequantize(packed_weight, state).to(torch.float16),
            )
            actual = linear_groupwise_w4_fp16(
                inputs,
                packed_weight,
                state,
                group_size=128,
                min_level=quantizer._impl.min_level,
            )

        stream.synchronize()
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)

    def test_rejects_multiple_input_rows(self):
        quantizer = BenfordQuantizer(
            n_bits=4,
            group_size=128,
            min_exponent=-3,
            benford_logic="groupwise",
        )
        weight = torch.randn((8, 128), device="cuda", dtype=torch.float16)
        packed_weight, state = quantizer.quantize(weight)
        with self.assertRaisesRegex(ValueError, "one input row"):
            linear_groupwise_w4_fp16(
                torch.randn((2, 128), device="cuda", dtype=torch.float16),
                packed_weight,
                state,
                group_size=128,
                min_level=quantizer._impl.min_level,
            )


if __name__ == "__main__":
    unittest.main()
