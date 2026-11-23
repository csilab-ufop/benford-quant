import unittest

import torch

from benford_quant.ops import dequantize_legacy_w4
from benford_quant.quantizer.benford_quantizer import BenfordQuantizer


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class LegacyCudaInterfaceTest(unittest.TestCase):
    def assert_matches_legacy(self, values, group_size):
        quantizer = BenfordQuantizer(
            n_bits=4,
            group_size=group_size,
            min_exponent=-3,
            benford_logic="legacy",
        )
        packed_indices, state = quantizer.quantize(values)
        levels = quantizer._impl.quantization_levels.to(values.device)

        expected = quantizer.dequantize(packed_indices, state)
        actual = dequantize_legacy_w4(packed_indices, state, levels)

        self.assertEqual(actual.dtype, torch.float32)
        self.assertEqual(actual.shape, values.shape)
        self.assertTrue(torch.equal(actual, expected))

    def test_all_256_packed_bytes(self):
        group_size = 16
        numel = 512
        quantizer = BenfordQuantizer(
            n_bits=4,
            group_size=group_size,
            min_exponent=-3,
            benford_logic="legacy",
        )
        packed_indices = torch.arange(
            256,
            device="cuda",
            dtype=torch.int16,
        ).to(torch.uint8)
        scales = torch.linspace(
            0.5,
            2.0,
            numel // group_size,
            device="cuda",
            dtype=torch.float16,
        ).reshape(-1, 1)
        levels = quantizer._impl.quantization_levels.to("cuda")
        state = {
            "scales": scales,
            "original_shape": (numel,),
            "pad_size": 0,
            "numel": numel,
            "group_size": group_size,
        }

        expected = quantizer.dequantize(packed_indices, state)
        actual = dequantize_legacy_w4(packed_indices, state, levels)

        self.assertTrue(torch.equal(actual, expected))

    def test_empty_tensor(self):
        group_size = 8
        quantizer = BenfordQuantizer(
            n_bits=4,
            group_size=group_size,
            min_exponent=-3,
            benford_logic="legacy",
        )
        packed_indices = torch.empty(0, device="cuda", dtype=torch.uint8)
        levels = quantizer._impl.quantization_levels.to("cuda")
        state = {
            "scales": torch.empty(
                (0, 1),
                device="cuda",
                dtype=torch.float16,
            ),
            "original_shape": (0,),
            "pad_size": 0,
            "numel": 0,
            "group_size": group_size,
        }

        actual = dequantize_legacy_w4(packed_indices, state, levels)

        self.assertEqual(actual.dtype, torch.float32)
        self.assertEqual(actual.shape, torch.Size([0]))

    def test_invalid_dtype_is_rejected(self):
        quantizer = BenfordQuantizer(
            n_bits=4,
            group_size=8,
            min_exponent=-3,
            benford_logic="legacy",
        )
        packed_indices = torch.zeros(4, device="cuda", dtype=torch.int16)
        levels = quantizer._impl.quantization_levels.to("cuda")
        state = {
            "scales": torch.ones((1, 1), device="cuda", dtype=torch.float16),
            "original_shape": (8,),
            "pad_size": 0,
            "numel": 8,
            "group_size": 8,
        }

        with self.assertRaisesRegex(RuntimeError, "torch.uint8"):
            dequantize_legacy_w4(packed_indices, state, levels)

    def test_invalid_level_count_is_rejected(self):
        packed_indices = torch.zeros(4, device="cuda", dtype=torch.uint8)
        levels = torch.zeros(15, device="cuda", dtype=torch.float16)
        state = {
            "scales": torch.ones((1, 1), device="cuda", dtype=torch.float16),
            "original_shape": (8,),
            "pad_size": 0,
            "numel": 8,
            "group_size": 8,
        }

        with self.assertRaisesRegex(RuntimeError, "exactly 16"):
            dequantize_legacy_w4(packed_indices, state, levels)

    def test_large_input(self):
        self.assert_matches_legacy(
            torch.randn(1_048_576, device="cuda", dtype=torch.float32),
            group_size=128,
        )

    def test_fp16_output_matches_fp32_then_cast(self):
        for group_size in (7, 128):
            with self.subTest(group_size=group_size):
                quantizer = BenfordQuantizer(
                    n_bits=4,
                    group_size=group_size,
                    min_exponent=-3,
                    benford_logic="legacy",
                )
                values = torch.randn(1031, device="cuda", dtype=torch.float32)
                packed_indices, state = quantizer.quantize(values)
                levels = quantizer._impl.quantization_levels.to(values.device)

                expected = quantizer.dequantize(
                    packed_indices,
                    state,
                ).to(torch.float16)
                actual = dequantize_legacy_w4(
                    packed_indices,
                    state,
                    levels,
                    output_dtype=torch.float16,
                )

                self.assertEqual(actual.dtype, torch.float16)
                self.assertTrue(torch.equal(actual, expected))

    def test_matches_legacy_pytorch_dequantizer_exactly(self):
        cases = [
            ((13,), 8),
            ((3, 5), 7),
            ((4, 8), 16),
        ]

        for shape, group_size in cases:
            with self.subTest(shape=shape, group_size=group_size):
                values = torch.randn(shape, device="cuda", dtype=torch.float32)
                self.assert_matches_legacy(values, group_size)

    def test_non_default_stream(self):
        stream = torch.cuda.Stream()

        with torch.cuda.stream(stream):
            values = torch.randn(4096, device="cuda", dtype=torch.float32)
            quantizer = BenfordQuantizer(
                n_bits=4,
                group_size=128,
                min_exponent=-3,
                benford_logic="legacy",
            )
            packed_indices, state = quantizer.quantize(values)
            levels = quantizer._impl.quantization_levels.to(values.device)
            expected = quantizer.dequantize(packed_indices, state)
            actual = dequantize_legacy_w4(packed_indices, state, levels)

        stream.synchronize()
        self.assertTrue(torch.equal(actual, expected))

    def test_specialized_group_sizes(self):
        for group_size in (32, 64, 128, 256):
            with self.subTest(group_size=group_size):
                values = torch.randn(
                    group_size * 2 + 3,
                    device="cuda",
                    dtype=torch.float32,
                )
                self.assert_matches_legacy(values, group_size)

    def test_unsupported_output_dtype_is_rejected(self):
        quantizer = BenfordQuantizer(
            n_bits=4,
            group_size=8,
            min_exponent=-3,
            benford_logic="legacy",
        )
        values = torch.randn(8, device="cuda", dtype=torch.float32)
        packed_indices, state = quantizer.quantize(values)
        levels = quantizer._impl.quantization_levels.to(values.device)

        with self.assertRaisesRegex(ValueError, "output_dtype"):
            dequantize_legacy_w4(
                packed_indices,
                state,
                levels,
                output_dtype=torch.bfloat16,
            )


if __name__ == "__main__":
    unittest.main()
