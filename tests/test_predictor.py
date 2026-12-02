import sys
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.predictor import ImageClassifier


class ImageClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checkpoint = (
            ROOT / "mobilenetv3_results" / "models" / "best_efficientnet_b0.pth"
        )

    def test_checkpoint_loads_and_returns_ranked_known_classes(self):
        classifier = ImageClassifier(self.checkpoint)
        predictions = classifier.predict(Image.new("RGB", (32, 32), "steelblue"))

        self.assertEqual(len(predictions), 3)
        self.assertTrue(all(item["label"] in classifier.class_names for item in predictions))
        self.assertEqual(
            [item["confidence"] for item in predictions],
            sorted((item["confidence"] for item in predictions), reverse=True),
        )
        self.assertLessEqual(sum(item["confidence"] for item in predictions), 1.00001)

    def test_missing_checkpoint_reports_exact_path(self):
        missing = ROOT / "does-not-exist.pth"
        with self.assertRaises(FileNotFoundError) as context:
            ImageClassifier(missing)
        self.assertIn(str(missing), str(context.exception))

    def test_invalid_top_k_is_rejected(self):
        classifier = ImageClassifier(self.checkpoint)
        with self.assertRaises(ValueError):
            classifier.predict(Image.new("RGB", (32, 32)), top_k=0)


if __name__ == "__main__":
    unittest.main()
