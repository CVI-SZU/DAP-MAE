"""Exercise the small, CPU-only helpers without importing the model stack."""

import ast
from pathlib import Path
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODELNET_LOADERS = (
    "datasets/ModelNetDataset.py",
    "datasets/ModelNetDatasetFewShot.py",
    "semantic_segmentation/data_utils/ModelNetDataLoader.py",
)


def _normalizer(path):
    # Importing the loaders requires the model stack; this function only needs NumPy.
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"), filename=path)
    helper = next(
        member
        for member in tree.body
        if isinstance(member, ast.FunctionDef) and member.name == "pc_normalize"
    )
    namespace = {"np": np}
    exec(compile(ast.Module(body=[helper], type_ignores=[]), path, "exec"), namespace)
    return namespace["pc_normalize"]


class ModelNetNormalizationTest(unittest.TestCase):
    def test_representable_zero_radius_returns_centered_zeros(self):
        for path in MODELNET_LOADERS:
            normalize = _normalizer(path)
            for dtype in (np.float32, np.float64):
                for count in (1, 4, 64):
                    with self.subTest(path=path, dtype=dtype, count=count):
                        original = np.tile(
                            np.array([1.0, -2.0, 0.5], dtype=dtype), (count, 1)
                        )
                        with np.errstate(divide="ignore", invalid="ignore"):
                            result = normalize(original)
                        np.testing.assert_array_equal(result, np.zeros_like(original))
                        self.assertEqual(result.dtype, dtype)

    def test_computed_zero_on_tiny_nonzero_cloud_returns_centered_values(self):
        for path in MODELNET_LOADERS:
            normalize = _normalizer(path)
            for dtype, scales in (
                (np.float32, (1e-30, 1e-35)),
                (np.float64, (1e-200, 1e-250)),
            ):
                for scale in scales:
                    with self.subTest(path=path, dtype=dtype, scale=scale):
                        original = np.array([[-scale, 0, 0], [scale, 0, 0]], dtype=dtype)
                        centered = original - original.mean(axis=0)
                        with np.errstate(divide="ignore", invalid="ignore", under="ignore"):
                            radius = np.sqrt(np.sum(centered**2, axis=1)).max()
                            self.assertEqual(radius, 0)
                            result = normalize(original)
                        # The narrow guard avoids division; it does not rescale this case.
                        np.testing.assert_array_equal(result, centered)

    def test_positive_radius_keeps_existing_formula_exactly(self):
        rng = np.random.default_rng(6781)
        for path in MODELNET_LOADERS:
            normalize = _normalizer(path)
            for dtype in (np.float32, np.float64):
                for count in (2, 4, 31, 128, 1024):
                    with self.subTest(path=path, dtype=dtype, count=count):
                        original = rng.uniform(-100, 100, (count, 3)).astype(dtype)
                        centered = original - original.mean(axis=0)
                        radius = np.sqrt(np.sum(centered**2, axis=1)).max()
                        expected = centered / radius
                        result = normalize(original)
                        self.assertEqual(result.tobytes(), expected.tobytes())
                        self.assertEqual(result.dtype, expected.dtype)


if __name__ == "__main__":
    unittest.main()
