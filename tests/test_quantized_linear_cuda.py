import unittest
from unittest import mock

import torch
import torch.nn.functional as functional

from benford_quant.models.wrapper import QuantizedLinear
from benford_quant.quantizer.benford_quantizer import BenfordQuantizer


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class QuantizedLinearCudaTest(unittest.TestCase):
    def test_legacy_fp16_forward_uses_fused_linear(self):
        original_layer = torch.nn.Linear(
            64,
            32,
            bias=True,
            device="cuda",
            dtype=torch.float16,
        )
        quantizer = BenfordQuantizer(
            n_bits=4,
            group_size=128,
            min_exponent=-3,
            benford_logic="legacy",
        )
        layer = QuantizedLinear(original_layer, quantizer)
        inputs = torch.randn(
            (1, 64),
            device="cuda",
            dtype=torch.float16,
        )

        expected_weight = quantizer.dequantize(
            layer.quantized_weight,
            layer.quant_state,
        ).to(torch.float16)
        expected = functional.linear(inputs, expected_weight, layer.bias)

        with mock.patch(
            "benford_quant.models.wrapper.dequantize_legacy_w4",
            side_effect=AssertionError("standalone dequantizer was used"),
        ):
            actual = layer(inputs)

        self.assertIsNotNone(layer._legacy_cuda_levels)
        self.assertEqual(actual.dtype, torch.float16)
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)

    def test_legacy_fp16_multirow_forward_uses_unfused_cuda_path(self):
        original_layer = torch.nn.Linear(
            64,
            32,
            bias=True,
            device="cuda",
            dtype=torch.float16,
        )
        quantizer = BenfordQuantizer(
            n_bits=4,
            group_size=128,
            min_exponent=-3,
            benford_logic="legacy",
        )
        layer = QuantizedLinear(original_layer, quantizer)
        inputs = torch.randn((4, 64), device="cuda", dtype=torch.float16)
        expected_weight = quantizer.dequantize(
            layer.quantized_weight,
            layer.quant_state,
        ).to(torch.float16)
        expected = functional.linear(inputs, expected_weight, layer.bias)

        with mock.patch(
            "benford_quant.models.wrapper.linear_legacy_w4_fp16",
            side_effect=AssertionError("fused linear was used"),
        ):
            actual = layer(inputs)

        self.assertTrue(torch.equal(actual, expected))

    def test_legacy_fp32_forward_uses_cuda_dequantizer(self):
        original_layer = torch.nn.Linear(
            32,
            16,
            bias=True,
            device="cuda",
            dtype=torch.float32,
        )
        quantizer = BenfordQuantizer(
            n_bits=4,
            group_size=64,
            min_exponent=-3,
            benford_logic="legacy",
        )
        layer = QuantizedLinear(original_layer, quantizer)
        inputs = torch.randn((3, 32), device="cuda", dtype=torch.float32)

        expected_weight = quantizer.dequantize(
            layer.quantized_weight,
            layer.quant_state,
        )
        expected = functional.linear(inputs, expected_weight, layer.bias)

        def fail_if_pytorch_dequantizer_is_used(*args, **kwargs):
            raise AssertionError("PyTorch dequantizer was used in forward")

        quantizer.dequantize = fail_if_pytorch_dequantizer_is_used
        actual = layer(inputs)

        self.assertEqual(actual.dtype, torch.float32)
        self.assertTrue(torch.equal(actual, expected))

    def test_legacy_forward_can_force_pytorch_dequantizer(self):
        original_layer = torch.nn.Linear(
            64,
            32,
            bias=True,
            device="cuda",
            dtype=torch.float16,
        )
        quantizer = BenfordQuantizer(
            n_bits=4,
            group_size=128,
            min_exponent=-3,
            benford_logic="legacy",
        )
        layer = QuantizedLinear(original_layer, quantizer)
        layer.enable_cuda_dequantizer = False
        layer.enable_fused_linear = False
        inputs = torch.randn((1, 64), device="cuda", dtype=torch.float16)

        original_dequantize = quantizer.dequantize
        expected_weight = original_dequantize(
            layer.quantized_weight,
            layer.quant_state,
        ).to(torch.float16)
        expected = functional.linear(inputs, expected_weight, layer.bias)
        calls = 0

        def tracked_dequantize(*args, **kwargs):
            nonlocal calls
            calls += 1
            return original_dequantize(*args, **kwargs)

        quantizer.dequantize = tracked_dequantize
        with mock.patch(
            "benford_quant.models.wrapper.dequantize_legacy_w4",
            side_effect=AssertionError("CUDA dequantizer was used"),
        ), mock.patch(
            "benford_quant.models.wrapper.linear_legacy_w4_fp16",
            side_effect=AssertionError("fused CUDA linear was used"),
        ):
            actual = layer(inputs)

        self.assertEqual(calls, 1)
        self.assertTrue(torch.equal(actual, expected))

    def test_legacy_forward_falls_back_when_cuda_extension_is_unavailable(self):
        original_layer = torch.nn.Linear(
            64,
            32,
            bias=True,
            device="cuda",
            dtype=torch.float16,
        )
        quantizer = BenfordQuantizer(
            n_bits=4,
            group_size=128,
            min_exponent=-3,
            benford_logic="legacy",
        )
        layer = QuantizedLinear(original_layer, quantizer)
        inputs = torch.randn((1, 64), device="cuda", dtype=torch.float16)

        original_dequantize = quantizer.dequantize
        expected_weight = original_dequantize(
            layer.quantized_weight,
            layer.quant_state,
        ).to(torch.float16)
        expected = functional.linear(inputs, expected_weight, layer.bias)

        with mock.patch(
            "benford_quant.models.wrapper.cuda_extension_available",
            return_value=False,
        ), mock.patch(
            "benford_quant.models.wrapper.dequantize_legacy_w4",
            side_effect=AssertionError("CUDA dequantizer was used"),
        ):
            actual = layer(inputs)

        self.assertTrue(torch.equal(actual, expected))

    def test_groupwise_fp32_forward_uses_cuda_dequantizer(self):
        original_layer = torch.nn.Linear(
            16,
            8,
            bias=True,
            device="cuda",
            dtype=torch.float32,
        )
        quantizer = BenfordQuantizer(
            n_bits=4,
            group_size=16,
            min_exponent=-3,
            benford_logic="groupwise",
        )
        layer = QuantizedLinear(original_layer, quantizer)
        inputs = torch.randn((2, 16), device="cuda", dtype=torch.float32)
        original_dequantize = quantizer.dequantize
        expected_weight = original_dequantize(
            layer.quantized_weight,
            layer.quant_state,
        )
        expected = functional.linear(inputs, expected_weight, layer.bias)

        def fail_if_pytorch_dequantizer_is_used(*args, **kwargs):
            raise AssertionError("PyTorch groupwise dequantizer was used")

        quantizer.dequantize = fail_if_pytorch_dequantizer_is_used
        actual = layer(inputs)

        self.assertIsNone(layer._legacy_cuda_levels)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)

    def test_groupwise_fp16_forward_uses_cuda_dequantizer(self):
        original_layer = torch.nn.Linear(
            64,
            32,
            bias=True,
            device="cuda",
            dtype=torch.float16,
        )
        quantizer = BenfordQuantizer(
            n_bits=4,
            group_size=128,
            min_exponent=-3,
            benford_logic="groupwise",
        )
        layer = QuantizedLinear(original_layer, quantizer)
        inputs = torch.randn((2, 64), device="cuda", dtype=torch.float16)
        original_dequantize = quantizer.dequantize
        expected_weight = original_dequantize(
            layer.quantized_weight,
            layer.quant_state,
        ).to(torch.float16)
        expected = functional.linear(inputs, expected_weight, layer.bias)

        def fail_if_pytorch_dequantizer_is_used(*args, **kwargs):
            raise AssertionError("PyTorch groupwise dequantizer was used")

        quantizer.dequantize = fail_if_pytorch_dequantizer_is_used
        actual = layer(inputs)

        self.assertEqual(actual.dtype, torch.float16)
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)

    def test_groupwise_single_row_fp16_forward_uses_fused_gemv(self):
        original_layer = torch.nn.Linear(
            128,
            32,
            bias=True,
            device="cuda",
            dtype=torch.float16,
        )
        quantizer = BenfordQuantizer(
            n_bits=4,
            group_size=128,
            min_exponent=-3,
            benford_logic="groupwise",
        )
        layer = QuantizedLinear(original_layer, quantizer)
        inputs = torch.randn((1, 128), device="cuda", dtype=torch.float16)
        expected_weight = quantizer.dequantize(
            layer.quantized_weight,
            layer.quant_state,
        ).to(torch.float16)
        expected = functional.linear(inputs, expected_weight, layer.bias)

        def fail_if_pytorch_dequantizer_is_used(*args, **kwargs):
            raise AssertionError("PyTorch groupwise dequantizer was used")

        quantizer.dequantize = fail_if_pytorch_dequantizer_is_used

        with mock.patch(
            "benford_quant.models.wrapper.dequantize_groupwise_w4",
            side_effect=AssertionError("standalone dequantizer was used"),
        ):
            actual = layer(inputs)

        self.assertEqual(actual.dtype, torch.float16)
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    unittest.main()
