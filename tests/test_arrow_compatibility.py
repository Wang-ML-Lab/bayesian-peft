"""CPU-only smoke test for the pinned data dependencies; no downloads or models."""

import tempfile
import unittest
from pathlib import Path

import brotli
import pyarrow as pa
from datasets import (
    Array2D,
    Dataset,
    Features,
    concatenate_datasets,
    load_dataset,
    load_from_disk,
)
from packaging.version import Version


class ArrowCompatibilityTest(unittest.TestCase):
    def test_security_versions(self):
        self.assertGreaterEqual(Version(pa.__version__), Version("26.0.1"))
        self.assertGreaterEqual(Version(brotli.__version__), Version("1.2.1"))

    def test_dataset_roundtrip(self):
        # Nested multiple-choice data resembles the ARC/OpenBookQA inputs.
        source = Dataset.from_dict({
            "question": ["Q1", "Q2"],
            "choices": [{"label": ["A", "B"], "text": ["a", "b"]},
                        {"label": ["A", "B"], "text": ["c", "d"]}],
            "label": [0, 1],
        })
        data = source.map(
            lambda batch: {"input_ids": [[1, 2] for _ in batch["question"]]},
            batched=True,
        )
        data = data.shuffle(seed=42).select([0, 1])
        self.assertEqual(len(data.filter(lambda row: row["label"] == 0)), 1)
        self.assertEqual(len(concatenate_datasets([data, data])), 4)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            data.save_to_disk(str(path / "arrow"))
            self.assertEqual(load_from_disk(str(path / "arrow")).to_dict(), data.to_dict())
            data.to_parquet(str(path / "data.parquet"), compression="brotli")
            restored = load_dataset(
                "parquet", data_files=str(path / "data.parquet"),
                split="train", cache_dir=str(path / "cache"),
            )
            self.assertEqual(restored.to_dict(), data.to_dict())

    def test_array_extension_roundtrip(self):
        data = Dataset.from_dict(
            {"x": [[[1.0, 2.0], [3.0, 4.0]]]},
            features=Features({"x": Array2D(shape=(2, 2), dtype="float32")}),
        )
        with tempfile.TemporaryDirectory() as tmp:
            data.save_to_disk(tmp)
            self.assertEqual(load_from_disk(tmp).to_dict(), data.to_dict())

    def test_brotli_roundtrip(self):
        payload = b"local benign data"
        self.assertEqual(brotli.decompress(brotli.compress(payload)), payload)


if __name__ == "__main__":
    unittest.main()
