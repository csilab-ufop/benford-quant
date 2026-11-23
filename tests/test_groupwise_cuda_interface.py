import unittest

import torch

from benford_quant.ops import dequantize_groupwise_w4
from benford_quant.quantizer.benford_quantizer import BenfordQuantizer


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class GroupwiseCudaInterfaceTest(unittest.TestCase):
    def assert_matches_groupwise(
        self,
        values: torch.Tensor,
        group_size: int,
        *,
        rtol: float = 2e-6,
        atol: float = 2e-7,
    ) -> None:
        quantizer = BenfordQuantizer(
            n_bits=4,
            group_size=group_size,
            min_exponent=-3,
            benford_logic="groupwise",
        )
        packed_indices, state = quantizer.quantize(values)
        expected = quantizer.dequantize(packed_indices, state)
        actual = dequantize_groupwise_w4(
            packed_indices,
            state,
            group_size=group_size,
            min_level=quantizer._impl.min_level,
        )

        self.assertEqual(actual.dtype, torch.float32)
        self.assertEqual(actual.shape, values.shape)
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)

    def test_preserves_current_sign_and_zero_cases(self):
        values = torch.tensor(
            [
                0.0, 0.2, 0.4, 0.8,
                -0.8, -0.4, -0.2, 0.0,
                0.0, 0.0, 0.0, 0.0,
                -0.8, 0.0, 0.2, 0.4,
                0.1, 0.2, 0.4, 0.8,
                -0.8, -0.4, -0.2, -0.1,
            ],
            device="cuda",
            dtype=torch.float32,
        )
        self.assert_matches_groupwise(values, group_size=4)

        quantizer = BenfordQuantizer(
            n_bits=4,
            group_size=4,
            min_exponent=-3,
            benford_logic="groupwise",
        )
        packed_indices, state = quantizer.quantize(values[:4])
        actual = dequantize_groupwise_w4(
            packed_indices,
            state,
            group_size=4,
            min_level=quantizer._impl.min_level,
        )
        self.assertTrue(torch.equal(actual, torch.zeros_like(actual)))

    def test_specialized_group_size_128(self):
        values = torch.randn(128 * 257, device="cuda", dtype=torch.float32)
        self.assert_matches_groupwise(values, group_size=128)

    def test_fp16_metadata_and_output(self):
        group_size = 128
        values = torch.randn(
            group_size * 31,
            device="cuda",
            dtype=torch.float16,
        )
        quantizer = BenfordQuantizer(
            n_bits=4,
            group_size=group_size,
            min_exponent=-3,
            benford_logic="groupwise",
        )
        packed_indices, state = quantizer.quantize(values)
        expected = quantizer.dequantize(packed_indices, state).to(torch.float16)
        actual = dequantize_groupwise_w4(
            packed_indices,
            state,
            group_size=group_size,
            min_level=quantizer._impl.min_level,
            output_dtype=torch.float16,
        )

        self.assertEqual(actual.dtype, torch.float16)
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-5)

    def test_padding_and_odd_group_size(self):
        values = torch.randn(13, device="cuda", dtype=torch.float32)
        self.assert_matches_groupwise(values, group_size=7)

    def test_empty_tensor(self):
        state = {
            "gmin": torch.empty(0, device="cuda", dtype=torch.float32),
            "gmax": torch.empty(0, device="cuda", dtype=torch.float32),
            "original_shape": (0,),
            "pad_size": 0,
        }
        actual = dequantize_groupwise_w4(
            torch.empty(0, device="cuda", dtype=torch.uint8),
            state,
            group_size=128,
            min_level=1e-3,
        )
        self.assertEqual(actual.shape, torch.Size([0]))

    def test_non_default_stream(self):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            values = torch.randn(4096, device="cuda", dtype=torch.float32)
            quantizer = BenfordQuantizer(
                n_bits=4,
                group_size=128,
                min_exponent=-3,
                benford_logic="groupwise",
            )
            packed_indices, state = quantizer.quantize(values)
            expected = quantizer.dequantize(packed_indices, state)
            actual = dequantize_groupwise_w4(
                packed_indices,
                state,
                group_size=128,
                min_level=quantizer._impl.min_level,
            )

        stream.synchronize()
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-7)

    def test_invalid_metadata_dtype_is_rejected(self):
        state = {
            "gmin": torch.zeros(1, device="cuda", dtype=torch.int32),
            "gmax": torch.zeros(1, device="cuda", dtype=torch.int32),
            "original_shape": (8,),
            "pad_size": 0,
        }
        with self.assertRaisesRegex(RuntimeError, "float16 or torch.float32"):
            dequantize_groupwise_w4(
                torch.zeros(4, device="cuda", dtype=torch.uint8),
                state,
                group_size=8,
                min_level=1e-3,
            )

    def test_unsupported_output_dtype_is_rejected(self):
        state = {
            "gmin": torch.full((1,), -1.0, device="cuda"),
            "gmax": torch.full((1,), 1.0, device="cuda"),
            "original_shape": (8,),
            "pad_size": 0,
        }
        with self.assertRaisesRegex(ValueError, "output_dtype"):
            dequantize_groupwise_w4(
                torch.zeros(4, device="cuda", dtype=torch.uint8),
                state,
                group_size=8,
                min_level=1e-3,
                output_dtype=torch.bfloat16,
            )


if __name__ == "__main__":
    unittest.main()
