import os
from pathlib import Path
import unittest
from unittest import mock

import benford_quant
from benford_quant.ops import (
    clear_cuda_extension_cache,
    cuda_extension_status,
)
from benford_quant.ops._extension import SOURCE_NAMES


class PackageCudaDistributionTest(unittest.TestCase):
    def tearDown(self):
        clear_cuda_extension_cache()

    def test_package_exposes_version(self):
        self.assertEqual(benford_quant.__version__, "0.2.0")

    def test_all_cuda_sources_are_shipped_next_to_package(self):
        package_dir = Path(benford_quant.__file__).resolve().parent
        source_dir = package_dir / "csrc"

        for source_name in SOURCE_NAMES:
            with self.subTest(source=source_name):
                self.assertTrue((source_dir / source_name).is_file())

        headers = sorted(source_dir.glob("*.h"))
        self.assertEqual(len(headers), 4)

    def test_cuda_backend_can_be_disabled_without_compilation(self):
        clear_cuda_extension_cache()
        with mock.patch.dict(os.environ, {"BENQ_ENABLE_CUDA": "0"}):
            status = cuda_extension_status()

        self.assertFalse(status.available)
        self.assertEqual(status.backend, "disabled")
        self.assertIn("BENQ_ENABLE_CUDA=0", status.reason)

    def test_status_has_actionable_backend_information(self):
        clear_cuda_extension_cache()
        status = cuda_extension_status()

        self.assertIn(status.backend, {"disabled", "unavailable", "jit", "precompiled"})
        self.assertIsInstance(status.reason, str)
        self.assertTrue(status.reason)
        self.assertTrue(status.sources_present)


if __name__ == "__main__":
    unittest.main()
